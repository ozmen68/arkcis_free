"""Ağ ve konum araçlarının tanımları. Biçim rastertools.py ile aynıdır."""
import geopandas as gpd
import pandas as pd

from . import geocode, network, symbology, territory
from .core import Layer, PaftaError


# Bu adları taşıyan alanlar formda ve rota panelinde hazır seçilir
GUESS = {"speed": ("hız", "hiz", "maxspeed", "speed", "kmh"), "oneway": ("yön", "yon", "oneway", "tek_yon", "tekyon", "tek yön"),
         "name": ("ad", "adi", "adı", "name", "yol_adi", "yol_adı", "yol adı", "street")}


def guess(key, names):
    return next((n for g in GUESS.get(key, ()) for n in names if n.lower() == g), None)


def _choices(d):
    return list(d.items())


NET = [("net", "Yol katmanı", "roads", None), ("cost", "Ölçüt", "choice", _choices(network.COSTS)),
       ("speed", "Hız alanı (km/sa)", "field:net", "Yok"), ("default", "Hız boşsa (km/sa)", "number", 50.0),
       ("oneway", "Tek yön alanı", "field:net", "Yok"), ("join", "Yollar nerede bağlanır", "choice", _choices(network.JOINS)),
       ("barriers", "Engeller", "vector", "Yok"), ("snap", "Noktanın yola en fazla uzaklığı (m)", "number", 500.0)]
WAY = ("Tek yön alanında F, FT, yes, 1 çizim yönünü; T, TF, -1 ters yönü gösterir. Diğer değerler iki yönlüdür. "
       "Kavşaklarda dönüş yasağı ve trafik hesaba katılmaz. Seçim ne olursa olsun ağ bütün yollardan kurulur.")
ORDER = {"Verilen sırada": "given", "Verilen sırada, başa dön": "given_return", "En iyi sıra (ilk durak sabit)": "free",
         "En iyi sıra (ilk ve son sabit)": "last", "En iyi sıra, başa dön": "return"}
TOWARD = {"Tesisten dışarı": True, "Tesise doğru": False}


def build(v, name=None):
    # Seçim olsa da ağ bütün yollardan kurulur; yoksa rota seçili birkaç yola sıkışır.
    return network.Network(v["net"].gdf, v["cost"], v["speed"], v["default"], v["oneway"], v["join"], name,
                           None if v["barriers"] is None else v["barriers"].subset())


def _names(v, layer, field):
    return network.labels(v[layer].subset(), v[field])


def _layers(*pairs):
    """Boş olmayan sonuçlar. Geometrisiz tablo da katman olur."""
    return [Layer(n, d if isinstance(d, gpd.GeoDataFrame) else gpd.GeoDataFrame(d, geometry=[None] * len(d))) for n, d in pairs if len(d)]


def _route(v):
    legs, halts, guide = network.route(build(v, v["name"]), v["stops"].subset(), _names(v, "stops", "sname"), v["mode"], v["snap"])
    legs = Layer("Rota", legs)
    legs.width, legs.color = 4.0, "#1f6fb2"
    guide = Layer("Yol tarifi", guide)
    guide.visible = False
    halts = Layer("Rota durakları", halts)
    halts.label_field = "sıra"
    return [guide, legs, halts]


def _service(v):
    area, roads = network.service_area(build(v), v["places"].subset(), _names(v, "places", "pname"), network.breaks_of(v["breaks"]),
                                       v["snap"], v["width"], not v["way"], v["rings"], v["merge"])
    ranges = list(dict.fromkeys(area.sort_values("üst_sınır")["aralık"]))
    area = Layer("Hizmet alanı", area.sort_values("üst_sınır", ascending=False))     # küçük sınır üstte çizilir
    area.opacity, area.cat_field = 0.7, "aralık"
    area.cats = [[r, c] for r, c in zip(ranges, symbology.ramp_hex("Mavi", len(ranges) + 1, True))]
    roads = Layer("Ulaşılan yollar", roads)
    roads.visible = False
    return [area, roads]


def _closest(v):
    out, lost = network.closest(build(v), v["events"].subset(), _names(v, "events", "ename"), v["places"].subset(),
                                _names(v, "places", "pname"), v["count"], v["limit"], v["snap"], v["way"])
    return _layers(("En yakın tesis", out), ("Ulaşılamayan olaylar", pd.DataFrame({"olay": lost})))


def _matrix(v):
    b = v["targets"]
    return Layer("Maliyet matrisi", network.matrix(build(v), v["origins"].subset(), _names(v, "origins", "oname"),
                                                   None if b is None else b.subset(),
                                                   None if b is None else _names(v, "targets", "tname"), v["limit"], v["snap"]))


def _allocate(v):
    out = network.allocate(build(v), v["demand"].subset(), _names(v, "demand", "dname"), v["weight"], v["sites"].subset(),
                           _names(v, "sites", "pname"), v["goal"], v["count"], v["limit"], v["snap"], v["fixed"], v["way"])
    return _layers(*reversed(list(zip(("Seçilen tesisler", "Talep bağlantıları", "Hizmet alamayan talep"), out))))


def _vehicles(v):
    a, b = network.vehicles(build(v), v["depot"].subset(), v["orders"].subset(), _names(v, "orders", "oname"), v["load"], v["capacity"],
                            v["count"], v["longest"], v["service"], v["snap"])
    a = Layer("Araç rotaları", a)
    a.width = 3.0
    b = Layer("Araç durakları", b)
    b.label_field = "sıra"
    return [a, b]


def _inspect(v):
    return _layers(*zip(("Ağ parçaları", "Yol uçları"), network.inspect(build(v))))


def _geocode(v):
    ranges = [v[k] for k in ("lf", "lt", "rf", "rt")]
    for a, b in ((ranges[0], ranges[1]), (ranges[2], ranges[3])):
        if bool(a) != bool(b):
            raise PaftaError("Kapı numarası aralığında ilk ve son numara alanlarını birlikte seç.")
    loc = geocode.Locator(v["ref"].gdf, v["street"], [v["z1"], v["z2"], v["z3"]], v["number"], ranges if any(ranges) else None)
    good, bad = geocode.match(v["a"].subset(), [v["f1"], v["f2"], v["f3"]], loc)
    return _found(v["a"].name, good, bad)


def _found(name, good, bad):
    if not len(good) and not len(bad):
        raise PaftaError("Tabloda adres yok.")
    return _layers((f"{name} - Bulunan adresler", good), (f"{name} - Bulunamayan adresler", bad))


def _online(v):
    return _found(v["a"].name, *geocode.online(v["a"].subset(), [v["f1"], v["f2"], v["f3"]], v["server"]))


def _reverse(v):
    loc = geocode.Locator(v["ref"].gdf, v["street"], [v["z1"], v["z2"]], v["number"])
    return geocode.nearest_address(v["p"].subset(), loc, v["limit"])


def _design(v):
    zones, members = territory.design(v["a"].subset(), v["field"], v["count"])
    zones = Layer("Bölgeler", zones)
    zones.label_field = "bölge"
    zones.categorize("bölge")
    return [Layer("Bölge üyeleri", members), zones]


def _huff(v):
    demand, stores = v["demand"].subset(), v["stores"].subset()
    names, cost = _names(v, "stores", "pname"), None
    if v["net"] is not None:
        net = network.Network(v["net"].gdf, "length")
        g, (a, b) = net.graph(network.points_of(demand, net.work), network.points_of(stores, net.work), snap=500.0)
        cost = g.table(a, b)
    return _layers(*zip(("Huff - Talep", "Huff - Merkezler"),
                        territory.huff(demand, v["weight"], stores, names, v["power"], v["exponent"], cost)))


def _field(key, label, layer, empty="Sıra numarası"):
    return key, label, f"field:{layer}", empty


REF = [("ref", "Yer verisi (adres noktaları ya da yollar)", "vector", None), ("street", "Yol adı alanı", "field:ref", None),
       _field("z1", "Mahalle alanı", "ref", "Yok"), _field("z2", "İlçe alanı", "ref", "Yok")]
ADDRESS = [("a", "Adres tablosu", "table", None), ("f1", "Adres alanı", "field:a", None),
           _field("f2", "Adresin devamı (ilçe gibi)", "a", "Yok"), _field("f3", "Adresin devamı (il gibi)", "a", "Yok")]

TOOLS = {
    "route": ("Ağ", "Rota", "Duraklar arasındaki en kısa ya da en hızlı yolu bulur; istenirse durakları sıralar. " + WAY,
              [("stops", "Duraklar", "points", None), _field("sname", "Durak adı", "stops"), ("mode", "Sıra", "choice", _choices(ORDER)), *NET,
               _field("name", "Yol adı (yol tarifi için)", "net", "Yok")], _route),
    "service": ("Ağ", "Hizmet alanı", "Tesislerden belirli süre ya da mesafede ulaşılan yerler. Sınırları noktalı virgülle ayır. " + WAY,
                [("places", "Tesisler", "points", None), _field("pname", "Tesis adı", "places"),
                 ("breaks", "Sınırlar (dakika ya da m)", "text", "5; 10; 15"), ("way", "Yön", "choice", _choices(TOWARD)),
                 ("rings", "Halkalar halinde", "check", True), ("merge", "Tesisleri birleştir", "check", False),
                 ("width", "Yol çevresi genişliği (m)", "number", 50.0), *NET], _service),
    "closest": ("Ağ", "En yakın tesis", "Her olay noktası için ağ üzerinden en yakın tesisleri ve yollarını bulur. " + WAY,
                [("events", "Olaylar", "points", None), _field("ename", "Olay adı", "events"), ("places", "Tesisler", "points", None),
                 _field("pname", "Tesis adı", "places"), ("count", "Olay başına tesis", "number", 1), ("way", "Yön", "choice", _choices(TOWARD)),
                 ("limit", "Üst sınır (0: yok)", "number", 0.0), *NET], _closest),
    "matrix": ("Ağ", "Maliyet matrisi", "Bütün kaynaklardan bütün hedeflere süre ya da mesafe. Çizgiler gösterim içindir; değerler yol üzerindendir.",
               [("origins", "Kaynaklar", "points", None), _field("oname", "Kaynak adı", "origins"),
                ("targets", "Hedefler", "points", "Kaynaklarla aynı"), _field("tname", "Hedef adı", "targets"),
                ("limit", "Üst sınır (0: yok)", "number", 0.0), *NET], _matrix),
    "allocate": ("Ağ", "Tesis yeri seç", "Aday yerler arasından en uygunlarını seçer ve talebi onlara dağıtır. Var olan tesisleri zorunlu tutmak için "
                 "değeri 1 ya da evet olan bir alan göster.",
                 [("demand", "Talep noktaları", "points", None), _field("dname", "Talep adı", "demand"),
                  ("weight", "Talep miktarı", "number_field:demand", "Hepsi 1"), ("sites", "Aday yerler", "points", None),
                  _field("pname", "Aday adı", "sites"), _field("fixed", "Zorunlu tesis alanı", "sites", "Yok"),
                  ("goal", "Amaç", "choice", _choices(network.GOALS)), ("count", "Seçilecek tesis sayısı", "number", 3),
                  ("limit", "Üst sınır (0: yok)", "number", 0.0), ("way", "Yön", "choice", _choices(TOWARD)), *NET], _allocate),
    "vehicles": ("Ağ", "Araç rotalarını planla", "Tek depodan çıkan araçlara siparişleri dağıtır. Kapasite ve tur sınırı 0 ise sınır yoktur. "
                 "Tur sınırı seçilen ölçütün birimindedir.",
                 [("depot", "Depo (ilk nokta)", "points", None), ("orders", "Siparişler", "points", None), _field("oname", "Sipariş adı", "orders"),
                  ("load", "Yük alanı", "number_field:orders", "Hepsi 1"), ("capacity", "Araç kapasitesi", "number", 0.0),
                  ("count", "En fazla araç", "number", 0), ("longest", "Bir turun sınırı", "number", 0.0),
                  ("service", "Durak başına süre (dk)", "number", 0.0), *NET], _vehicles),
    "inspect": ("Ağ", "Ağı denetle", "Kopuk yol parçalarını, çıkmaz uçları ve birbirine değmeyen yakın uçları gösterir.", NET, _inspect),
    "geocode": ("Adres", "Adres eşle", "Adresleri kendi yer verinle, internete göndermeden konumlandırır. Yer verisi kapı numaralı noktalar ya da "
                "numara aralıklı yollar olabilir.",
                [*ADDRESS, *REF, _field("z3", "İl alanı", "ref", "Yok"), _field("number", "Kapı numarası alanı", "ref", "Yok"),
                 _field("lf", "Sol taraf ilk no", "ref", "Yok"), _field("lt", "Sol taraf son no", "ref", "Yok"),
                 _field("rf", "Sağ taraf ilk no", "ref", "Yok"), _field("rt", "Sağ taraf son no", "ref", "Yok")], _geocode),
    "reverse": ("Adres", "Noktanın adresini bul", "Her noktaya en yakın kaydın adresini yazar.",
                [("p", "Noktalar", "vector", None), *REF, _field("number", "Kapı numarası alanı", "ref", "Yok"),
                 ("limit", "En fazla uzaklık (m)", "number", 200.0)], _reverse),
    "online": ("Adres", "Adres ara (çevrimiçi)", "Adresler yazdığın sunucuya gönderilir; gizli adreslerde kullanma. Varsayılan sunucu OpenStreetMap "
               "Nominatim'dir: saniyede bir adres, tek seferde en fazla 200. © OpenStreetMap katkıcıları",
               [*ADDRESS, ("server", "Sunucu", "text", "https://nominatim.openstreetmap.org")], _online),
    "design": ("Bölge ve pazar", "Bölge tasarla", "Alanları (mahalle gibi) seçilen değerin toplamı dengeli, her biri tek parça bölgelere ayırır.",
               [("a", "Alanlar", "polygons", None), ("field", "Dengelenecek değer", "number_field:a", "Alan sayısı"),
                ("count", "Bölge sayısı", "number", 4)], _design),
    "huff": ("Bölge ve pazar", "Pazar payı (Huff)", "Müşterilerin merkezleri seçme olasılığını büyüklük ve uzaklıktan hesaplar.",
             [("demand", "Müşteri noktaları", "vector", None), ("weight", "Talep miktarı", "number_field:demand", "Hepsi 1"),
              ("stores", "Merkezler", "points", None), _field("pname", "Merkez adı", "stores"),
              ("power", "Büyüklük (m² gibi)", "number_field:stores", "Hepsi eşit"), ("exponent", "Uzaklık üssü", "number", 2.0),
              ("net", "Yol katmanı", "roads", "Kuş uçuşu")], _huff),
    "thiessen": ("Bölge ve pazar", "En yakın merkez alanları (Thiessen)", "Her noktaya diğerlerinden yakın olan yerleri alan olarak çizer.",
                 [("p", "Noktalar", "points", None)], lambda v: territory.thiessen(v["p"].subset())),
    "summarize": ("Bölge ve pazar", "Alana göre özetle", "Her alanın içindeki nesneleri sayar; seçilen değerin toplamını ve ortalamasını ekler. "
                  "Sınırı aşan çizgi ve alanlar içeride kalan payı kadar sayılır.",
                  [("a", "Alanlar", "polygons", None), ("b", "Özetlenecek katman", "vector", None),
                   ("field", "Değer", "number_field:b", "Yalnızca say")],
                  lambda v: territory.summarize(v["a"].subset(), v["b"].subset(), v["field"])),
}
