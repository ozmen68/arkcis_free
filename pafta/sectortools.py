"""Sektör menüsündeki araçların tanımları. Biçim nettools.py ile aynıdır."""
import geopandas as gpd

from . import linear
from .core import Layer, PaftaError


def _table(name, data):
    return Layer(name, data if isinstance(data, gpd.GeoDataFrame) else gpd.GeoDataFrame(data, geometry=[None] * len(data)))


# --- doğrusal referans
def _routes(v):
    g, skipped = linear.create(v["lines"].subset(), v["id"], v["how"], v["from"], v["to"], v["scale"], v["origin"], linear.CORNERS[v["corner"]], v["gaps"])
    return _road(f"{v['lines'].name} - ölçülü yol" + (f" ({skipped} çizgi ölçüsüz)" if skipped else ""), g)


def _road(name, g):
    out = Layer(name, g)
    out.color, out.width = "#8a4b08", 3.0
    return out


def _measured(v):
    layer = v["lines"]
    if not layer.path:
        raise PaftaError("Bu katman bir dosyadan açılmamış. M değerleri yalnızca kaynak dosyadan okunur.")
    return _road(f"{layer.name} - ölçülü yol", linear.from_source(layer.path, layer.sublayer, v["id"])[0])


def _calibrate(v):
    g, used, left = linear.calibrate(v["routes"].gdf, v["id"], v["points"].subset(), v["pid"], v["m"], v["reach"])
    return _road(f"{v['routes'].name} - kalibre ({used} nokta" + (f", {left} nokta kullanılmadı)" if left else ")"), g)


def _events(v):
    g, state = linear.events(v["routes"].gdf, v["id"], v["table"].subset(), v["tid"], v["from"], v["to"], v["offset"])
    good = g.geometry.notna().to_numpy()
    if not good.any():
        raise PaftaError("Hiçbir olay yola yerleşmedi: " + ", ".join(f"{k} ({n})" for k, n in state.value_counts().items()))
    out = Layer(f"{v['table'].name} - olaylar", g[good].reset_index(drop=True))
    out.width, out.color = 5.0, "#c0392b"
    bad = g[~good].drop(columns="geometry").reset_index(drop=True)
    return [out] + ([_table(f"{v['table'].name} - yerleşmeyenler", bad)] if len(bad) else [])


def _locate(v):
    g, left = linear.locate(v["routes"].gdf, v["id"], v["layer"].subset(), v["reach"])
    if not len(g):
        raise PaftaError(f"Hiçbir nesne yola {v['reach']:g} m'den yakın değil.")
    return Layer(f"{v['layer'].name} - yol ölçüsü" + (f" ({left} nesne yola uzak)" if left else ""), g)


def _stations(v):
    pts, ticks = linear.stations(v["routes"].subset(), v["id"], v["step"], v["tick"], v["style"])
    pts = Layer("Kilometraj", pts)
    pts.label_field, pts.size = "etiket", 5.0
    return ([Layer("Kilometraj çentikleri", ticks)] if ticks is not None and len(ticks) else []) + [pts]


def _overlay(v):
    data = linear.overlay(v["a"].subset(), (v["aid"], v["a0"], v["a1"]), v["b"].subset(), (v["bid"], v["b0"], v["b1"]), v["how"])
    return _table(f"{v['a'].name} + {v['b'].name}", data)


def _dissolve(v):
    return _table(f"{v['table'].name} - birleşik", linear.dissolve(v["table"].subset(), (v["id"], v["from"], v["to"]), v["by"]))


ROUTES = [("routes", "Ölçülü yol katmanı", "roads", None), ("id", "Yol adı alanı", "field:routes", None)]
SPAN = (("Başlangıç ölçüsü", None), ("Bitiş ölçüsü", None))

TOOLS = {
    "route_create": ("Doğrusal referans", "Yol oluştur (ölçülendir)", "Aynı adı taşıyan çizgilerden kilometrajlı yol üretir. Ölçü, dosya biçimi değişse de korunur.",
                     [("lines", "Çizgi katmanı", "roads", None), ("id", "Yol adı alanı", "field:lines", None),
                      ("how", "Ölçü", "choice", [("Uzunluktan", "length"), ("Başlangıç ve bitiş alanından", "fields")]),
                      ("from", "Başlangıç ölçüsü alanı", "number_field:lines", "Yok"), ("to", "Bitiş ölçüsü alanı", "number_field:lines", "Yok"),
                      ("scale", "Metre başına ölçü (km için 0,001)", "number", 1.0), ("origin", "İlk ölçü", "number", 0.0),
                      ("corner", "Yolun başladığı köşe", "choice", [(k, k) for k in linear.CORNERS]), ("gaps", "Parçalar arasındaki boşluğu ölçüye kat", "check", False)], _routes),
    "route_read": ("Doğrusal referans", "Dosyadaki M değerlerini al", "ArcGIS'te hazırlanmış ölçülü yolları (.gdb, .gpkg, .shp) Pafta'nın ölçü tablosuna çevirir.",
                   [("lines", "Çizgi katmanı", "roads", None), ("id", "Yol adı alanı", "field:lines", None)], _measured),
    "route_calibrate": ("Doğrusal referans", "Yolu noktalarla kalibre et", "Ölçüsü bilinen noktalardan (km taşı gibi) yolun ölçülerini düzeltir.",
                        [*ROUTES, ("points", "Ölçü noktaları", "points", None), ("pid", "Noktadaki yol adı alanı", "field:points", None),
                         ("m", "Ölçü alanı", "number_field:points", None), ("reach", "Yola en fazla uzaklık (m)", "number", 50.0)], _calibrate),
    "route_events": ("Doğrusal referans", "Olayları yola yerleştir", "Yol adı ve ölçü taşıyan tabloyu haritaya çizer. Bitiş alanı seçilirse çizgi, seçilmezse nokta olur.",
                     [*ROUTES, ("table", "Olay tablosu", "table", None), ("tid", "Tablodaki yol adı alanı", "field:table", None), ("from", "Ölçü (başlangıç) alanı", "number_field:table", None),
                      ("to", "Bitiş alanı", "number_field:table", "Yok (nokta olay)"), ("offset", "Kaydırma alanı (m, sağ artı)", "number_field:table", "Yok")], _events),
    "route_locate": ("Doğrusal referans", "Nesnelerin yol ölçüsünü bul", "Noktanın kaçıncı kilometrede olduğunu; çizgi ve alanların hangi ölçüler arasında kaldığını yazar.",
                     [*ROUTES, ("layer", "Katman", "vector", None), ("reach", "Yola en fazla uzaklık (m)", "number", 50.0)], _locate),
    "route_stations": ("Doğrusal referans", "Kilometraj işaretleri", "Yol boyunca eşit aralıkla etiketli nokta ve çentik üretir.",
                       [*ROUTES, ("step", "Aralık (yol ölçüsü birimi)", "number", 1000.0), ("tick", "Çentik uzunluğu (m, 0: yok)", "number", 0.0),
                        ("style", "Etiket", "choice", [("1+000", "km"), ("Sayı", "plain")])], _stations),
    "route_overlay": ("Doğrusal referans", "Olay tablolarını çakıştır", "İki tabloyu yol ölçüsüne göre kesiştirir ya da birleştirir; örneğin kaplama ile hız sınırı.",
                      [("a", "Birinci tablo", "table", None), ("aid", "Yol adı alanı", "field:a", None), ("a0", SPAN[0][0], "number_field:a", None), ("a1", SPAN[1][0], "number_field:a", None),
                       ("b", "İkinci tablo", "table", None), ("bid", "Yol adı alanı", "field:b", None), ("b0", SPAN[0][0], "number_field:b", None), ("b1", SPAN[1][0], "number_field:b", None),
                       ("how", "İşlem", "choice", [("Kesişim (ikisi de varsa)", "inner"), ("Birleşim (biri varsa)", "outer")])], _overlay),
    "route_dissolve": ("Doğrusal referans", "Olayları birleştir", "Aynı değeri taşıyan, uç uca ya da üst üste gelen aralıkları tek satır yapar.",
                       [("table", "Olay tablosu", "table", None), ("id", "Yol adı alanı", "field:table", None), ("from", SPAN[0][0], "number_field:table", None),
                        ("to", SPAN[1][0], "number_field:table", None), ("by", "Aynı olması gereken alanlar", "fields_any:table", None)], _dissolve),
}
