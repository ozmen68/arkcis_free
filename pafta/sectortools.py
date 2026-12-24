"""Sektör menüsündeki araçların tanımları. Biçim nettools.py ile aynıdır."""
import geopandas as gpd
import numpy as np

from . import aviation, linear, topo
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


# --- havacılık
def _runway(v):
    return aviation.Runway(v["runway"].subset(), v["z0"], v["z1"], v["kind"], v["code"])


def _ols(v):
    out = Layer("Engel sınırlama yüzeyleri", _runway(v).surfaces())
    out.cat_field, out.opacity, out.width = "yüzey", 0.6, 0.3
    out.cats = [["Konik", "#c9d6e2"], ["İç yatay", "#9fb8cc"], ["Geçiş", "#e8b04b"], ["Yaklaşma 1", "#2b6cb0"], ["Yaklaşma 2", "#2b6cb0"],
                ["Kalkış 1", "#7fa88b"], ["Kalkış 2", "#7fa88b"], ["Pist şeridi", "#4a5560"]]
    return out


def _obstacles(v):
    layer = v["layer"]
    g = layer.subset()
    top = linear.numbers(g, v["ground"], "Zemin kotu") if v["ground"] else np.zeros(len(g))
    if v["height"]:
        top = top + linear.numbers(g, v["height"], "Yükseklik")
    elif not v["ground"]:
        raise PaftaError("Zemin kotu ya da yükseklik alanlarından en az birini seç.")
    data, left = aviation.check(_runway(v), g, top)
    n = int((data["durum"] == "Engel").sum())
    out = Layer(f"{layer.name} - engel denetimi ({n} engel" + (f", {left} kayıtta kot yok)" if left else ")"), data)
    out.cat_field, out.size = "durum", 10.0
    out.cats = [["Engel", "#d7301f"], ["Uygun", "#2e8b57"], ["Dışında", "#9aa3ab"]]
    return out


# --- topoğrafik üretim
def _sheets(v):
    datum = topo.DATUMS[v["datum"]]
    if v["name"].strip():
        import pandas as pd
        g = pd.concat([topo.sheet(n, datum) for n in v["name"].replace(";", ",").split(",") if n.strip()], ignore_index=True)
    elif v["area"] is None:
        raise PaftaError("Bir katman seç ya da pafta adı yaz.")
    else:
        g = topo.index(v["area"].subset(), v["scale"], datum)
    out = Layer("Paftalar", g)
    out.label_field, out.opacity = "pafta", 0.35
    return out


def _grid(v):
    layer = v["area"]
    degrees = v["kind"] == "degree"
    g = topo.grid(layer.subset(), v["step"] / 60 if degrees else v["step"], layer.crs, degrees)
    out = Layer("Coğrafi ağ" if degrees else "Kilometre gridi", g)
    out.color, out.width, out.label_field = "#5b6b7b", 1.0, "etiket"
    return out


def _coverage(v):
    return topo.coverage(v["layer"].subset(), v["tolerance"])


def _smooth(v):
    return topo.smooth(v["layer"].subset(), v["times"])


def _buildings(v):
    return topo.buildings(v["layer"].subset(), v["near"], v["least"], v["tolerance"])


def _thin(v):
    g, n = topo.thin(v["layer"].subset(), v["least"])
    return Layer(f"{v['layer'].name} - seyreltilmiş ({n} çizgi atıldı)", g)


RUNWAY = [("runway", "Pist ekseni (tek çizgi)", "roads", None), ("z0", "Çizginin başındaki eşik kotu (m)", "number", 0.0), ("z1", "Çizginin sonundaki eşik kotu (m)", "number", 0.0),
          ("kind", "Pist türü", "choice", [(k, k) for k in aviation.RULES]), ("code", "Kod numarası", "choice", [(str(k), k) for k in (4, 3, 2, 1)])]
OLS = "ICAO Ek 14, Cilt I'in 2030 öncesi ölçüleri kullanılır. Resmî iş için SHGM'nin güncel yayınıyla karşılaştır. "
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
    "ols": ("Havacılık", "Engel sınırlama yüzeyleri", OLS + "Yüzeyler 3B sahnede kendi kotunda görünür.", RUNWAY, _ols),
    "ols_check": ("Havacılık", "Engel denetimi", OLS + "Bina, direk ve ağaçların yüzeyleri ne kadar aştığını hesaplar.",
                  [*RUNWAY, ("layer", "Engeller", "vector", None), ("ground", "Zemin kotu alanı", "number_field:layer", "Yok"),
                   ("height", "Yükseklik alanı", "number_field:layer", "Yok")], _obstacles),
    "sheets": ("Topoğrafik üretim", "Pafta bölümlemesi", "Seçilen alana değen Türkiye paftalarını adlarıyla çizer. Ad yazarsan (I29-a1 gibi) o paftayı bulur. Seri pafta çıktısında kullanılabilir.",
               [("area", "Alan", "vector", "Yok"), ("scale", "Ölçek", "choice", [(f"1:{s:,}".replace(",", "."), s) for s in (25_000, 100_000, 50_000, 10_000, 5_000, 2_000, 1_000)]),
                ("name", "Pafta adı (virgülle ayır)", "text", ""), ("datum", "Datum", "choice", [(k, k) for k in topo.DATUMS])], _sheets),
    "grid": ("Topoğrafik üretim", "Grid ve coğrafi ağ", "Haritanın üzerine etiketli kilometre gridi ya da enlem boylam ağı çizer.",
             [("area", "Alan", "vector", None), ("kind", "Tür", "choice", [("Kilometre gridi", "metre"), ("Enlem ve boylam", "degree")]), ("step", "Aralık (m ya da dakika)", "number", 1000.0)], _grid),
    "simplify": ("Genelleştirme", "Ortak sınırları koruyarak sadeleştir", "İl, ilçe ve parsel gibi bitişik alanlarda boşluk açmadan köşe azaltır.",
                 [("layer", "Alan katmanı", "polygons", None), ("tolerance", "Tolerans (m)", "number", 10.0)], _coverage),
    "smooth": ("Genelleştirme", "Yumuşat", "Çizgi ve alanların köşelerini yuvarlar.", [("layer", "Katman", "vector", None), ("times", "Yineleme (1-6)", "number", 2.0)], _smooth),
    "buildings": ("Genelleştirme", "Binaları genelleştir", "Yakın binaları birleştirir, küçükleri atar, ayrıntıyı azaltır.",
                  [("layer", "Bina katmanı", "polygons", None), ("near", "Birleştirme uzaklığı (m)", "number", 10.0), ("least", "En küçük alan (m²)", "number", 25.0),
                   ("tolerance", "Ayrıntı toleransı (m)", "number", 1.0)], _buildings),
    "thin": ("Genelleştirme", "Kısa çıkmazları at", "Yol ya da dere ağını seyreltir; bağlantı bozulmaz.", [("layer", "Çizgi katmanı", "roads", None), ("least", "En kısa uzunluk (m)", "number", 100.0)], _thin),
}
