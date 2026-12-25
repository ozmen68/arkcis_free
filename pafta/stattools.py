"""İstatistik araçlarının tanımları. Biçim rastertools.py ile aynıdır."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.affinity

from . import core, geostat, network, spatialstat as ss, symbology, timestat
from .core import Layer, PaftaError


def _choices(d):
    return list(d.items())


def _note(name, rows):
    """Ölçü, değer ve açıklamadan oluşan sonuç tablosu."""
    t = pd.DataFrame([(a, core.fmt(b, 4) if isinstance(b, (float, np.floating)) else str(b), c) for a, b, c in rows], columns=["ölçü", "değer", "açıklama"])
    return Layer(name, gpd.GeoDataFrame(t, geometry=[None] * len(t)))


def _table(name, frame):
    return Layer(name, gpd.GeoDataFrame(frame, geometry=[None] * len(frame)))


def _back(d, layer, frame):
    """Sonucu katmanın kendi koordinat sisteminde, özgün alanlarıyla verir."""
    out = d.gdf.copy()
    for c in frame:
        out[c] = frame[c]
    return out.to_crs(layer.gdf.crs)


def _sure(p):
    return "rastgele dağılımla açıklanamaz (%99 güven)" if p < .01 else "rastgele dağılımla açıklanamaz (%95 güven)" if p < .05 else "rastgele dağılımdan ayırt edilemiyor"


def _hot_layer(name, gdf, field="sınıf"):
    out = Layer(name, gdf)
    out.cat_field, out.cats = field, [[a, b] for a, b in zip(ss.HOT, ss.HOT_COLORS)]
    return out


# --- kriging
def _krige(v, path):
    table, note, m = geostat.krige(v["v"], path, v["field"], v["cell"], v["shape"], v["kind"], v["what"], v["n"], v["reach"], v["angle"], v["ratio"],
                                   v["limit"], (v["nugget"], v["sill"], v["range"]), v["helper"], v["v2"], v["field2"])
    text = {"ortalama_hata": "0'a yakın olmalı: tahmin yanlı değil demektir", "KOKH": "tipik tahmin hatası, verinin biriminde; küçük olması iyidir",
            "ortalama_standart_hata": "modelin söylediği hata; KOKH'ye yakın olmalı", "ölçekli_KOKH": "1'e yakın olmalı: 1'den büyükse hata olduğundan küçük gösteriliyor",
            "R2": "ölçülen ile tahmin edilenin uyumu", "yardımsız_KOKH": "yardımcı veri kullanılmasaydı; KOKH bundan küçükse yardımcı veri işe yarıyor",
            "ilişki": "ölçümle yardımcı veri arasında; -1 ya da 1'e yakınsa güçlü, 0'a yakınsa zayıf"}
    rows = [("Model", m.shape, "seçilen variogram"), ("Külçe", m.nugget, "çok yakın iki ölçüm arasındaki fark"), ("Kısmi eşik", m.sill, "uzaklıkla açıklanan değişim"),
            ("Menzil (m)", m.reach, "bundan uzak noktalar ilişkisiz sayılır"), *((k, note[k], t) for k, t in text.items() if k in note)]
    cross = Layer("Çapraz doğrulama", table)
    cross.visible = False
    lags = _table("Variogram", pd.DataFrame({"uzaklık_m": m.lags, "yarı_varyans": m.gammas, "model": m.gamma(m.lags), "çift_sayısı": m.pairs}))
    return None, cross, lags, _note("Kriging özeti", rows)


# --- desen
def _moran(v, p):
    d, x = ss._one(v["layer"], v["field"])
    w = ss.weights(d, v["near"], v["value"])
    i, mean, z, pv = ss.moran(x, w)
    rows = [("Moran I", i, "artı: benzer değerler yan yana; eksi: farklı değerler yan yana"), ("Beklenen", mean, "rastgele dağılımda"), ("z puanı", z, ""),
            ("p değeri", pv, _sure(pv)), ("Sonuç", "rastgele" if pv >= .05 else "kümelenmiş" if i > mean else "dağınık", f"“{v['field']}” değerlerinin deseni")]
    if x.min() >= 0:
        g, gm, gz, gp = ss.general_g(x, w)
        rows += [("Genel G", g, "yüksek ve düşük değerlerden hangisi kümeleniyor"), ("Genel G z puanı", gz, _sure(gp)),
                 ("Kümelenen", "belirgin değil" if gp >= .05 else "yüksek değerler" if gz > 0 else "düşük değerler", "")]
    return _note(f"{v['layer'].name} - özilinti", rows)


def _bydist(v, p):
    d, x = ss._one(v["layer"], v["field"])
    return _table(f"{v['layer'].name} - uzaklığa göre özilinti", ss.by_distance(d, x, v["steps"], v["start"], v["step"]))


def _hot(v, p):
    d, x = ss._one(v["layer"], v["field"])
    z, pv, kind = ss.hot_spots(x, ss.weights(d, v["near"], v["value"]), v["fdr"])
    return _hot_layer("Sıcak ve soğuk noktalar", _back(d, v["layer"], {"Gi_z": z, "Gi_p": pv, "sınıf": kind}))


def _lisa(v, p):
    d, x = ss._one(v["layer"], v["field"])
    i, pv, kind = ss.local_moran(x, ss.weights(d, v["near"], v["value"]), int(v["tries"]), correct=v["fdr"])
    out = Layer("Küme ve aykırı değerler", _back(d, v["layer"], {"yerel_I": i, "p_benzetim": pv, "grup": kind}))
    out.cat_field, out.cats = "grup", [[a, b] for a, b in zip(ss.GROUPS, ("#d7301f", "#2b6cb0", "#fdae84", "#9ecae1", "#c8ccd0"))]
    return out


def _area(v, d):
    if v["area"] is not None:
        a = shapely.union_all(v["area"].subset().to_crs(d.crs).geometry.values)
        ok = shapely.contains_xy(a, *d.xy.T)
        if ok.sum() < 10:
            raise PaftaError("Çalışma alanının içinde en az 10 nesne olmalı.")
        return a, d.xy[ok]
    a = shapely.multipoints(d.xy).convex_hull
    if a.area <= 0:
        raise PaftaError("Noktalar tek bir doğru üzerinde. Çalışma alanı seç.")
    # Dış nokta sınırı gerçek alandan hep küçüktür ve sonucu "dağınık" yönüne kaydırır (Ripley ve Rasson düzeltmesi)
    corners = len(a.exterior.coords) - 1
    grow = 1 / np.sqrt(1 - min(corners / len(d.xy), .5))
    return shapely.affinity.scale(a, grow, grow, origin="centroid"), d.xy


def _nearest(v, p):
    a, xy = _area(v, d := ss.data(v["layer"], []))
    seen, want, ratio, z, pv = ss.nearest_ratio(xy, a.area)
    return _note(f"{v['layer'].name} - en yakın komşu", [
        ("Gözlenen ortalama uzaklık (m)", seen, ""), ("Beklenen ortalama uzaklık (m)", want, "aynı alanda rastgele dağılımda"),
        ("Oran", ratio, "1'den küçük: kümelenmiş, büyük: dağınık"), ("z puanı", z, ""), ("p değeri", pv, _sure(pv)), ("Alan (km²)", a.area / 1e6, "sonuç bu alana bağlıdır")])


def _ripley(v, p):
    a, xy = _area(v, ss.data(v["layer"], []))
    return _table(f"{v['layer'].name} - Ripley K", ss.ripley(xy, a, v["steps"], v["far"], v["tries"]))


def _spread(v, p):
    d = ss.data(v["layer"], [v["weight"]] if v["weight"] else [], 3)
    w = d.x[:, 0] if v["weight"] else np.ones(len(d.xy))
    if w.min() < 0 or w.sum() <= 0:
        raise PaftaError("Ağırlıklar eksi olamaz ve toplamı sıfırdan büyük olmalı.")
    names = d.gdf[v["group"]].astype("string").fillna("(boş)").to_numpy() if v["group"] else np.full(len(w), "Tümü")
    spots, rings = [], []
    for name in pd.unique(names):
        k = names == name
        if k.sum() < 3 or w[k].sum() <= 0:
            continue
        c, m, far, axes, way = ss.spread(d.xy[k], w[k], v["size"])
        spots += [(name, "ortalama merkez", int(k.sum()), shapely.Point(c)), (name, "ortanca merkez", int(k.sum()), shapely.Point(m))]
        rings += [(name, "standart uzaklık", far, far, np.nan, shapely.Point(c).buffer(far, 64)), (name, "yön elipsi", *axes, way, ss.ellipse(c, axes, way))]
    if not spots:
        raise PaftaError("Her grupta en az 3 nesne olmalı.")
    a = Layer("Merkezler", gpd.GeoDataFrame(spots, columns=["grup", "tür", "nesne", "geometry"], crs=d.crs).to_crs(v["layer"].gdf.crs))
    b = Layer("Dağılım", gpd.GeoDataFrame(rings, columns=["grup", "tür", "büyük_yarıçap_m", "küçük_yarıçap_m", "yön_derece", "geometry"], crs=d.crs).to_crs(v["layer"].gdf.crs))
    b.fill, b.width, b.label_field, a.size, a.cat_field = 0.0, 2.0, "grup" if v["group"] else None, 10.0, "tür"
    a.cats = [["ortalama merkez", "#d7301f"], ["ortanca merkez", "#2b6cb0"]]
    b.cat_field, b.cats = "tür", [["standart uzaklık", "#6b7785"], ["yön elipsi", "#d7301f"]]
    return [b, a]


# --- kümeleme
def _palette(n):
    base = ["#1f6fb2", "#d9762b", "#3b8f4a", "#c8372d", "#8a5bb0", "#8c6239", "#cf6fa5", "#c9b21b", "#2aa6a6", "#5a6672"]
    return [base[k % len(base)] for k in range(n)]


def _density(v, p):
    d = ss.data(v["layer"], [])
    lab, reach = ss.density_clusters(d.xy, v["method"], v["least"], v["reach"])
    n = lab.max() + 1
    out = Layer("Yoğunluk kümeleri", _back(d, v["layer"], {"küme": np.where(lab < 0, 0, lab + 1)}))
    out.cat_field, out.cats = "küme", [["0", "#c9ced3"], *([str(k + 1), c] for k, c in enumerate(_palette(min(n, 200))))]
    size = np.bincount(lab[lab >= 0], minlength=n)
    return [out, _note("Küme özeti", [("Küme sayısı", int(n), ""), ("Kümesiz nesne", int((lab < 0).sum()), "haritada gri, küme = 0"), (
        "En büyük küme", int(size.max(initial=0)), "nesne"), *([("Arama uzaklığı (m)", reach, "sen vermediysen veriden seçildi")] if reach else [])])]


def _groups(v, p):
    d = ss.data(v["layer"], v["fields"])
    lab, score, tried = ss.groups(d, v["count"], v["together"])
    out = Layer("Gruplar", _back(d, v["layer"], {"grup": lab}))
    out.cat_field, out.cats = "grup", [[str(k + 1), c] for k, c in enumerate(_palette(lab.max()))]
    mean = pd.DataFrame(d.x, columns=v["fields"]).groupby(lab).mean()
    mean.insert(0, "nesne", np.bincount(lab)[1:])
    mean = mean.rename_axis("grup").reset_index()
    return [out, _table("Grup ortalamaları", mean), _table("Grup sayısı seçimi", tried)]


# --- regresyon
def _xy_names(v):
    names = [f for f in v["fields"] if f != v["y"]]
    if not names:
        raise PaftaError("En az bir açıklayıcı alan seç; bağımlı alan açıklayıcı olamaz.")
    return names


def _residuals(name, gdf, field):
    out = Layer(name, gdf)
    out.graduate(field, n=7, ramp="Kırmızı-Mavi", reverse=True)
    return out


REG = {"R2": "açıklanan değişim payı", "düzeltilmiş_R2": "alan sayısına göre düzeltilmiş", "AICc": "modelleri karşılaştırmak için; küçük olan iyidir", "F_p": "0,05'ten küçükse model anlamlı",
       "Koenker_p": "0,05'ten küçükse ilişki yere göre değişiyor olabilir: dayanıklı p değerlerini kullan, yerel regresyonu dene",
       "JB_p": "0,05'ten küçükse artıklar normal dağılmıyor", "açıklanan_sapma": "R² karşılığı", "etkin_parametre": "yerel modellerin toplam karmaşıklığı", "komşu_sayısı": "her yerel modelde kullanılan nesne"}


def _autocorr(d, e):
    i, _, z, p = ss.moran(e, ss.weights(d, "knn", min(8, len(e) - 1)))
    return [("Artıkların Moran I değeri", i, "artıklar kümeleniyorsa modelde eksik bir etken var"), ("Artık Moran p", p, _sure(p))]


def _regress(v, p):
    names = _xy_names(v)
    d = ss.data(v["layer"], [v["y"], *names])
    y, x = d.x[:, 0], d.x[:, 1:]
    table, note, guess, e, se = ss.ols(y, x, names) if v["family"] == "ols" else ss.glm(y, x, names, v["family"])
    return [_residuals("Regresyon artıkları", _back(d, v["layer"], {"tahmin": guess, "artık": e, "std_artık": se}), "std_artık"), _table("Katsayılar", table),
            _note("Regresyon özeti", [*((k, val, REG.get(k, "")) for k, val in note.items()), *_autocorr(d, e)])]


def _gwr(v, p):
    names = _xy_names(v)
    d = ss.data(v["layer"], [v["y"], *names])
    b, r2, guess, se, note = ss.gwr(d.xy, d.x[:, 0], d.x[:, 1:], names and int(v["n"]))
    cols = {"tahmin": guess, "artık": d.x[:, 0] - guess, "std_artık": se, "yerel_R2": r2, "sabit": b[:, 0], **{f"k_{n}": b[:, i + 1] for i, n in enumerate(names)}}
    out = Layer("Yerel regresyon", _back(d, v["layer"], cols))
    out.graduate(f"k_{names[0]}", n=7, ramp="Kırmızı-Mavi", reverse=True)
    return [out, _note("Yerel regresyon özeti", [*((k, val, REG.get(k, "")) for k, val in note.items()), *_autocorr(d, d.x[:, 0] - guess)])]


def _forest(v, p):
    names = _xy_names(v)
    d = ss.data(v["layer"], names)
    raw = d.gdf[v["y"]]
    if v["classes"] or not core.is_number(raw):
        ok, y, classes = raw.notna().to_numpy(), raw.astype("string").to_numpy(dtype=object), True
    else:
        y = pd.to_numeric(raw, errors="coerce").to_numpy("float64", na_value=np.nan)
        ok, classes = np.isfinite(y), False
    if ok.sum() < 20:
        raise PaftaError("Rastgele orman için bağımlı alanı dolu en az 20 kayıt gerekir.")
    if classes and len(np.unique(y[ok])) < 2:
        raise PaftaError("Bağımlı alanda en az iki farklı sınıf olmalı.")
    target = v["target"] or v["layer"]
    missing = [n for n in names if n not in target.gdf]
    if missing:
        raise PaftaError(f"Tahmin katmanında şu alanlar yok: {', '.join(missing)}")
    t = ss.data(target, names, 1) if v["target"] else d
    seen, new, table, note = ss.forest(y[ok], d.x[ok], names, t.x, classes)
    cols = {"tahmin": new}
    out = Layer("Orman tahmini", _back(t, target, cols))
    if classes:
        kinds = sorted(pd.unique(new))
        out.cat_field, out.cats = "tahmin", [[str(k), c] for k, c in zip(kinds, _palette(len(kinds)))]
    else:
        out.graduate("tahmin", n=7, ramp="Algısal")
    text = "ağaçların görmediği kayıtlarda ölçüldü; haritadaki eğitim kayıtlarında tahmin olduğundan iyi görünür"
    return [out, _table("Değişken önemi", table), _note("Orman özeti", [(k, val, text if k != "n" else "eğitim kaydı") for k, val in note.items()])]


# --- zaman
def _emerging(v, p):
    c, x, starts, crs = timestat.cube(v["layer"], v["time"], v["cell"], v["step"], v["every"], v["value"])
    table, z, reach = timestat.emerging(c, x, v["reach"], v["back"], v["fdr"])
    out = Layer("Yükselen sıcak noktalar", timestat.squares(c, v["cell"], table, crs).to_crs(v["layer"].gdf.crs))
    colors = {"sıcak": dict(zip(timestat.KINDS, ("#ff2d1a", "#e8590c", "#8f0d0d", "#c92a2a", "#f28b82", "#f4a582", "#f7c59f", "#d8a7a0"))),
              "soğuk": dict(zip(timestat.KINDS, ("#1a8cff", "#2b6cb0", "#0b2f6b", "#1f4e9c", "#8bb8e8", "#a6c8ea", "#c5dcf2", "#a7b6c9")))}
    seen = [k for side in colors for name in timestat.KINDS if (k := f"{name} {side}") in set(table["desen"])]
    out.cat_field, out.cats = "desen", [*([k, colors[k.split()[-1]][k.rsplit(" ", 1)[0]]] for k in seen), ["desen yok", "#ececE6"]]
    count = table["desen"].value_counts()
    rows = [("Zaman dilimi", x.shape[1], f"{starts[0]:%d.%m.%Y} tarihinden başlayarak"), ("Hücre", x.shape[0], "en az bir olay içeren"), ("Komşuluk uzaklığı (m)", reach, ""),
            *((k, int(n), timestat.KINDS.get(k.rsplit(" ", 1)[0], "")) for k, n in count.items())]
    total = _table("Zaman dizisi", pd.DataFrame({"dönem": starts, "toplam": x.sum(0)}))
    return [out, total, _note("Uzay-zaman özeti", rows)]


L = ("layer", "Katman", "vector", None)
F = ("field", "Değer alanı", "number_field:layer", None)
W = [("near", "Komşuluk", "choice", _choices(ss.NEAR)), ("value", "Komşu sayısı ya da uzaklık (m, 0: kendiliğinden)", "number", 0.0)]
FDR = ("fdr", "Çok sayıda sınama için düzelt (önerilir)", "check", True)
AREA = ("area", "Çalışma alanı", "polygons", "Noktaları saran alan")
X = ("fields", "Açıklayıcı alanlar", "fields:layer", None)
Y = ("y", "Bağımlı alan", "number_field:layer", None)

TOOLS = {
    "krige": ("Kriging", "Kriging", "Ölçüm noktalarından en olası yüzeyi ve belirsizliğini hesaplar. Variogram veriden bulunur; çapraz doğrulama özeti haritaya eklenir. "
              "Elle model için menzil, külçe ve kısmi eşiği doldur.",
              [("v", "Ölçüm noktaları", "vector", None), ("field", "Değer alanı", "number_field:v", None), ("cell", "Hücre boyutu (m)", "cell_m", None),
               ("what", "Sonuç", "choice", _choices(geostat.WHAT)), ("limit", "Eşik (olasılık için)", "number", 0.0), ("kind", "Yöntem", "choice", _choices(geostat.KINDS)),
               ("shape", "Variogram modeli", "choice", [("Otomatik (en iyi tahmin eden)", "Otomatik"), *((s, s) for s in geostat.SHAPES)]), ("n", "Komşu nokta sayısı", "number", 16.0),
               ("reach", "Variogramın bakacağı uzaklık (m, 0: kendiliğinden)", "number", 0.0), ("angle", "Uzun menzilin yönü (derece)", "number", 0.0),
               ("helper", "Yardımcı raster (yardımcı rasterli yöntem için)", "raster", "Yok"), ("v2", "Yardımcı ölçümler (eş kriging için)", "vector", "Yok"),
               ("field2", "Yardımcı değer alanı", "number_field:v2", "Yok"),
               ("ratio", "Kısa menzil / uzun menzil (1: yön yok)", "number", 1.0), ("range", "Elle menzil (m, 0: kendiliğinden)", "number", 0.0),
               ("nugget", "Elle külçe", "number", 0.0), ("sill", "Elle kısmi eşik", "number", 1.0)], _krige, "kriging", "value"),
    "moran": ("Desen", "Mekânsal özilinti (Moran I ve genel G)", "Benzer değerler haritada bir araya mı geliyor?", [L, F, *W], _moran, None, None),
    "moran_distance": ("Desen", "Uzaklığa göre özilinti", "Kümelenmenin en belirgin olduğu uzaklığı bulur; sıcak nokta aracında kullan.",
                       [L, F, ("steps", "Adım sayısı", "number", 10.0), ("start", "İlk uzaklık (m, 0: kendiliğinden)", "number", 0.0), ("step", "Artış (m, 0: kendiliğinden)", "number", 0.0)],
                       _bydist, None, None),
    "nearest": ("Desen", "En yakın komşu oranı", "Nesnelerin yerleri kümelenmiş mi, dağınık mı?", [L, AREA], _nearest, None, None),
    "ripley": ("Desen", "Ripley K", "Kümelenmenin hangi uzaklıklarda olduğunu, aynı alandaki rastgele dağılımla karşılaştırır.",
               [L, AREA, ("steps", "Uzaklık sayısı", "number", 20.0), ("far", "En büyük uzaklık (m, 0: kendiliğinden)", "number", 0.0), ("tries", "Benzetim sayısı", "number", 99.0)], _ripley, None, None),
    "spread": ("Desen", "Merkez, standart uzaklık ve yön elipsi", "Dağılımın ortasını, genişliğini ve yönünü çizer.",
               [L, ("weight", "Ağırlık alanı", "number_field:layer", "Yok"), ("group", "Grup alanı", "field:layer", "Yok"), ("size", "Standart sapma katı", "number", 1.0)], _spread, None, None),
    "hot": ("Sıcak nokta ve küme", "Sıcak nokta analizi (Gi*)", "Yüksek ve düşük değerlerin istatistikçe anlamlı kümeleri.", [L, F, *W, FDR], _hot, None, None),
    "lisa": ("Sıcak nokta ve küme", "Küme ve aykırı değer (yerel Moran)", "Kümelerin yanında çevresine benzemeyen nesneleri de bulur.",
             [L, F, *W, ("tries", "Benzetim sayısı", "number", 999.0), FDR], _lisa, None, None),
    "density": ("Sıcak nokta ve küme", "Yoğunluğa göre kümele", "Sık noktaları küme yapar, seyrek olanları dışarıda bırakır.",
                [L, ("method", "Yöntem", "choice", [("DBSCAN (tek uzaklık)", "DBSCAN"), ("HDBSCAN (değişen yoğunluk)", "HDBSCAN")]), ("least", "Kümedeki en az nokta", "number", 10.0),
                 ("reach", "Arama uzaklığı (m, 0: kendiliğinden)", "number", 0.0)], _density, None, None),
    "groups": ("Sıcak nokta ve küme", "Benzer nesneleri grupla", "Seçilen alanları benzeyen nesneleri gruplar. Grup sayısı boş bırakılırsa en ayrık olanı seçilir.",
               [L, ("fields", "Alanlar", "fields:layer", None), ("count", "Grup sayısı (0: kendiliğinden)", "number", 0.0), ("together", "Gruplar haritada bitişik olsun", "check", False)],
               _groups, None, None),
    "regress": ("Regresyon", "Regresyon", "Bir alanı diğerleriyle açıklar; artıkları haritaya çizer.",
                [L, Y, X, ("family", "Model", "choice", [("Doğrusal (en küçük kareler)", "ols"), ("Lojistik (0/1)", "logit"), ("Poisson (sayım)", "poisson")])], _regress, None, None),
    "gwr": ("Regresyon", "Yerel regresyon (GWR)", "İlişkinin yere göre nasıl değiştiğini gösterir. En fazla 10.000 nesne.",
            [L, Y, X, ("n", "Komşu sayısı (0: en iyisini bul)", "number", 0.0)], _gwr, None, None),
    "forest": ("Regresyon", "Rastgele ormanla tahmin", "Eğri ve karmaşık ilişkileri de öğrenir; başka bir katman için tahmin üretebilir.",
               [L, ("y", "Bağımlı alan", "field:layer", None), X, ("target", "Tahmin edilecek katman", "vector", "Aynı katman"), ("classes", "Sayıları sınıf say", "check", False)], _forest, None, None),
    "emerging": ("Zaman", "Yükselen sıcak noktalar (uzay-zaman)", "Olayları hücrelere ve zaman dilimlerine ayırır; yeni, kalıcı, yoğunlaşan ya da zayıflayan sıcak noktaları bulur.",
                 [L, ("time", "Zaman alanı", "field:layer", None), ("cell", "Hücre boyutu (m)", "cell_m", None), ("step", "Zaman adımı", "choice", [(k, k) for k in ("Ay", "Hafta", "Gün", "Saat", "Üç ay", "Yıl")]),
                  ("every", "Adımda kaç birim olsun", "number", 1.0), ("value", "Toplanacak alan", "number_field:layer", "Olay sayısı"),
                  ("reach", "Komşuluk uzaklığı (m, 0: kendiliğinden)", "number", 0.0), ("back", "Komşu sayılan önceki adım", "number", 1.0), FDR], _emerging, None, None),
}
