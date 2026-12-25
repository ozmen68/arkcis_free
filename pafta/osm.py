"""OpenStreetMap: .osm ve .pbf dosyalarından rota için hazır yollar ve adresler; ekrandaki alanın verisini konusuna göre indirme."""
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

ROADS, ADDRESSES = "Yollar (rota için)", "Adresler"
EXT = {".osm", ".pbf"}
# Hız sınırı yazılmamış yollar için varsayılanlar (km/sa)
SPEED = {"motorway": 120, "trunk": 90, "primary": 70, "secondary": 60, "tertiary": 50, "unclassified": 40, "residential": 30,
         "living_street": 20, "service": 20, "road": 30, "motorway_link": 60, "trunk_link": 50, "primary_link": 50, "secondary_link": 40,
         "tertiary_link": 40}


def tag(data, key):
    if key in data:
        return data[key].astype("string")
    text = data["other_tags"].astype("string") if "other_tags" in data else pd.Series(pd.NA, data.index, dtype="string")
    return text.str.extract(rf'(?:^|,)"{key}"=>"((?:[^"\\]|\\.)*)"', expand=False).str.replace('\\"', '"', regex=False)


def roads(path, most=None):
    kinds = ", ".join(f"'{k}'" for k in SPEED)
    d = pyogrio.read_dataframe(path, layer="lines", where=f"highway IN ({kinds})", max_features=most)
    limit = tag(d, "maxspeed").str.extract(r"^\s*(\d+)\s*(mph)?")
    speed = pd.to_numeric(limit[0]) * limit[1].notna().map({True: 1.609344, False: 1.0})
    speed = speed.where(speed > 0).fillna(d["highway"].map(SPEED).astype("Float64")).astype("float64").round()
    way = tag(d, "oneway").str.lower()
    turning = tag(d, "junction").isin(["roundabout", "circular"]) | (d["highway"] == "motorway")
    way = way.mask(way.isna() & turning, "yes")     # döner kavşak ve otoyol yazılmasa da tek yönlüdür
    way = way.map({"yes": "F", "true": "F", "1": "F", "-1": "T", "reverse": "T"}).fillna("B")
    return gpd.GeoDataFrame({"osm_id": d["osm_id"], "ad": d["name"].astype("string").fillna(tag(d, "ref")), "tür": d["highway"], "hız": speed,
                             "yön": way, "erişim": tag(d, "access"), "köprü": tag(d, "bridge")}, geometry=d.geometry.values, crs=d.crs)


def addresses(path, most=None):
    parts = []
    for layer in ("points", "multipolygons"):
        try:
            d = pyogrio.read_dataframe(path, layer=layer, where="other_tags LIKE '%\"addr:%'", max_features=most)
        except pyogrio.errors.DataLayerError:
            continue
        geo = d.geometry if layer == "points" else d.geometry.representative_point()
        out = {"yol": tag(d, "addr:street").fillna(tag(d, "addr:place")), "no": tag(d, "addr:housenumber"),
               "mahalle": tag(d, "addr:neighbourhood").fillna(tag(d, "addr:suburb")).fillna(tag(d, "addr:quarter")),
               "ilçe": tag(d, "addr:district"), "il": tag(d, "addr:province").fillna(tag(d, "addr:city")), "ad": d["name"].astype("string")}
        parts.append(gpd.GeoDataFrame(out, geometry=geo.values, crs=d.crs))
    out = pd.concat(parts, ignore_index=True)
    return out[out["yol"].notna()].reset_index(drop=True)


READ = {ROADS: roads, ADDRESSES: addresses}

# --- indirme --------------------------------------------------------------------
SERVER = "https://overpass-api.de/api/interpreter"
MAX_AREA, MAX_BYTES = 1000, 400_000_000         # km², bayt; genel sunucuyu yormamak için
OWN = "Kendi etiketim"
# konu: (etiketler, geometri türleri, ek sütunlar)
THEMES = {
    "Yollar": (["highway"], None, {}),
    "Binalar": (["building"], ["Alan"], {"kat": "building:levels", "yükseklik": "height", "adres": "addr:street", "kapı": "addr:housenumber"}),
    "İş yerleri ve kurumlar": (["amenity", "shop", "office", "tourism", "leisure", "healthcare", "craft"], ["Nokta"],
                               {"işletme": "brand", "saatler": "opening_hours", "telefon": "phone", "site": "website", "adres": "addr:street", "kapı": "addr:housenumber"}),
    "Su": (["waterway", "natural=water", "natural=coastline", "natural=spring", "natural=wetland"], ["Nokta", "Çizgi", "Alan"], {"mevsimlik": "intermittent"}),
    "Arazi kullanımı ve yeşil alan": (["landuse", "leisure=park", "natural=wood", "natural=scrub", "natural=grassland", "natural=bare_rock", "natural=beach"], ["Alan"], {}),
    "Toplu taşıma": (["public_transport", "railway", "highway=bus_stop", "amenity=ferry_terminal", "aeroway"], ["Nokta", "Çizgi"], {"hat": "ref", "işleten": "operator"}),
    "İdari sınırlar": (["boundary=administrative"], ["Alan"], {"düzey": "admin_level"}),
    "Adresler": (["addr:housenumber"], None, {}),
    OWN: ([], ["Nokta", "Çizgi", "Alan"], {}),
}
WORDS = {
    "yes": "belirtilmemiş", "school": "okul", "kindergarten": "anaokulu", "university": "üniversite", "college": "yüksekokul", "hospital": "hastane", "clinic": "klinik",
    "doctors": "muayenehane", "dentist": "diş hekimi", "pharmacy": "eczane", "place_of_worship": "ibadethane", "mosque": "cami", "church": "kilise", "bank": "banka", "atm": "bankamatik",
    "restaurant": "lokanta", "cafe": "kafe", "fast_food": "hazır yemek", "bakery": "fırın", "supermarket": "süpermarket", "convenience": "bakkal", "butcher": "kasap",
    "hairdresser": "kuaför", "clothes": "giyim", "fuel": "akaryakıt", "parking": "otopark", "police": "polis", "fire_station": "itfaiye", "post_office": "postane",
    "townhall": "belediye", "library": "kütüphane", "hotel": "otel", "museum": "müze", "attraction": "gezi yeri", "viewpoint": "manzara noktası", "park": "park",
    "playground": "oyun alanı", "pitch": "spor sahası", "stadium": "stadyum", "marketplace": "pazar yeri", "toilets": "tuvalet", "fountain": "çeşme", "drinking_water": "içme suyu",
    "bench": "bank (oturma)", "residential": "konut", "apartments": "apartman", "house": "ev", "detached": "müstakil ev", "commercial": "ticari", "industrial": "sanayi",
    "retail": "perakende", "farmland": "tarla", "farmyard": "çiftlik", "orchard": "meyve bahçesi", "vineyard": "bağ", "forest": "orman", "wood": "ağaçlık", "scrub": "çalılık",
    "grass": "çim", "grassland": "otlak", "meadow": "çayır", "cemetery": "mezarlık", "quarry": "taş ocağı", "construction": "inşaat", "military": "askerî", "greenhouse": "sera",
    "greenhouse_horticulture": "seracılık", "bare_rock": "çıplak kaya", "beach": "kumsal", "river": "nehir", "stream": "dere", "canal": "kanal", "ditch": "hendek", "drain": "drenaj",
    "dam": "baraj", "water": "su yüzeyi", "coastline": "kıyı çizgisi", "spring": "kaynak", "wetland": "sulak alan", "rail": "demiryolu", "subway": "metro", "tram": "tramvay",
    "station": "istasyon", "platform": "peron", "bus_stop": "otobüs durağı", "ferry_terminal": "iskele", "runway": "pist", "administrative": "idari sınır"}


def selectors(themes, own=""):
    out = [t for name in themes for t in THEMES[name][0]]
    if OWN in themes:
        own = own.strip()
        if not re.fullmatch(r"[\w:.-]+(=[^\"\\\[\]=;]+)?", own):
            raise _error("Etiketi anahtar=değer biçiminde yaz. Örnek: amenity=school ya da yalnızca power")
        out.append(own)
    return list(dict.fromkeys(out))


def _error(text):
    from .core import PaftaError            # core bu modülü kullandığı için geç yüklenir
    return PaftaError(text)


def query(box, tags):
    west, south, east, north = box
    parts = "".join("nwr" + "".join(f'["{x}"' if i == 0 else f'="{x}"' for i, x in enumerate(t.split("=", 1))) + "];" for t in tags)
    return f"[out:xml][timeout:180][maxsize:{MAX_BYTES}][bbox:{south:.6f},{west:.6f},{north:.6f},{east:.6f}];({parts});(._;>;);out body;"


def _pick(path, tags, kinds, extra, own):
    """Dosyadan bir konunun nesneleri: {geometri türü: tablo}."""
    keys = {}
    for t in tags:
        k, _, v = t.partition("=")
        keys.setdefault(k, set()).add(v)
    out = {}
    for kind, layers in {"Nokta": ["points"], "Çizgi": ["lines"], "Alan": ["multipolygons"]}.items():
        parts = []
        for layer in layers + (["multipolygons"] if kinds == ["Nokta"] else []):
            if kind not in kinds:
                continue
            d = pyogrio.read_dataframe(path, layer=layer)
            if not len(d):
                continue
            sort, raw = pd.Series(pd.NA, d.index, dtype="string"), pd.Series(pd.NA, d.index, dtype="string")
            for k, wanted in keys.items():
                v = tag(d, k)
                ok = v.notna() & sort.isna() & ("" in wanted or v.isin(list(wanted)))
                sort, raw = sort.mask(ok, k), raw.mask(ok, v)
            d, sort, raw = d[sort.notna()], sort[sort.notna()], raw[sort.notna()]
            ids = d["osm_id"].astype("string")
            if "osm_way_id" in d:
                ids = ids.fillna(d["osm_way_id"].astype("string"))
            geo = d.geometry.representative_point() if kind == "Nokta" and layer != "points" else d.geometry
            cols = {"osm_id": ids, "ad": d["name"].astype("string"), "tür": raw.map(WORDS).astype("string").fillna(raw), "osm_etiketi": sort + "=" + raw}
            cols |= {name: tag(d, key) for name, key in extra.items()}
            if own:
                cols["öbür_etiketler"] = d["other_tags"].astype("string") if "other_tags" in d else pd.NA
            parts.append(gpd.GeoDataFrame(cols, geometry=geo.values, crs=d.crs))
        parts = [p for p in parts if len(p)]
        if parts:
            out[kind] = pd.concat(parts, ignore_index=True)
    return out


def download(box, themes, path, own="", server=SERVER, report=lambda t: None):
    """Enlem boylam kutusundaki veriyi konu konu katmanlara ayırıp GeoPackage'a yazar: yazılan katman adları.

    Seçilen alanı yalnızca verilen Overpass sunucusuna gönderir."""
    from .core import PaftaError, export
    from .online import AGENT
    if not themes:
        raise PaftaError("En az bir konu seç.")
    if not server.startswith(("https://", "http://")):
        raise PaftaError("Sunucu adresi https:// ile başlamalı.")
    path = Path(path)
    if path.suffix.lower() != ".gpkg":
        raise PaftaError("Çıktı bir GeoPackage (.gpkg) dosyası olmalı.")
    if path.exists():
        raise PaftaError(f"{path.name} zaten var. Başka bir ad seç.")
    tags = selectors(themes, own)
    size = abs(gpd.GeoSeries([shapely.box(*box)], crs=4326).to_crs(6933).area.iloc[0]) / 1e6
    if size > MAX_AREA:
        raise PaftaError(f"Alan {size:,.0f} km². Tek seferde en fazla {MAX_AREA:,} km² indirilir; haritayı yakınlaştır.".replace(",", ".")
                         + "\nİl ya da ülke boyu veri için download.geofabrik.de adresindeki .pbf dosyasını indirip “Veri aç” ile açabilirsin.")
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "veri.osm"
        req = urllib.request.Request(server, urllib.parse.urlencode({"data": query(box, tags)}).encode(), {"User-Agent": AGENT})
        report("Sunucu veriyi hazırlıyor…")
        try:
            with urllib.request.urlopen(req, timeout=200) as r, open(raw, "wb") as f:
                while block := r.read(1 << 18):
                    f.write(block)
                    report(f"İndiriliyor: {f.tell() / 1e6:.1f} MB")
                    if f.tell() > MAX_BYTES:
                        raise PaftaError("Bu alanda veri çok fazla. Haritayı yakınlaştır ya da daha az konu seç.")
                total = f.tell()
        except urllib.error.HTTPError as exc:
            busy = exc.code in (429, 503, 504)
            raise PaftaError("OpenStreetMap sunucusu şu an yoğun. Birkaç dakika sonra ya da daha küçük bir alanla yeniden dene." if busy
                             else f"Sunucu isteği kabul etmedi ({exc.code}).") from exc
        except OSError as exc:
            raise PaftaError(f"OpenStreetMap sunucusuna ulaşılamadı: {exc}") from exc
        with open(raw, "rb") as f:
            f.seek(max(0, total - 4000))
            end = f.read()
        # sunucu yarıda kestiği yanıtı da başarılı gösterir; eksik veri sessizce kullanılmamalı
        if b"runtime error" in end or not end.rstrip().endswith(b"</osm>"):
            raise PaftaError("Sunucu veriyi yarıda kesti; alan ya da konu sayısı fazla olabilir. Haritayı yakınlaştırıp yeniden dene.")
        report("Katmanlara ayrılıyor…")
        found = {}
        for name in themes:
            wanted, kinds, extra = THEMES[name]
            if name == "Yollar":
                found["Yollar"] = roads(raw)
            elif name == "Adresler":
                found["Adresler"] = addresses(raw)
            else:
                got = _pick(raw, [tags[-1]] if name == OWN else wanted, kinds, extra, name == OWN)
                title = tags[-1].replace("=", " ").replace(":", " ") if name == OWN else name
                found |= {title if len(kinds) == 1 else f"{title} ({kind.lower()})": g for kind, g in got.items()}
        found = {n: g for n, g in found.items() if len(g)}
        if not found:
            raise PaftaError("Bu alanda seçtiğin konularda kayıt yok.")
        new = Path(folder) / "veri.gpkg"
        for n, g in found.items():
            export(g, new, n, replace=True, multi=True)
        shutil.move(new, path)
    return list(found)
