"""Ölçme: nokta listesi (NCN ve metin), koordinat özet çizelgesi, ortak noktalarla dönüşüm, alan hesabıyla ifraz.

Türkiye'deki alışkanlığa uyulur: Y sağa (doğu), X yukarı (kuzey); açılar grad ve kuzeyden saat yönünedir."""
import math
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import stats
from shapely import affinity

from .core import PaftaError

ORDERS = {"Kendiliğinden bul": "auto", "Ad, Y (sağa), X (yukarı), Z": "yx", "Ad, X (yukarı), Y (sağa), Z": "xy"}
METHODS = {"Benzerlik (Helmert, 4 parametre)": "benzerlik", "Afin (6 parametre)": "afin", "Yalnızca öteleme": "öteleme"}


# --- nokta listesi --------------------------------------------------------------
def _text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1254"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _num(t):
    t = t.strip()
    if re.fullmatch(r"[+-]?\d+,\d+", t):
        t = t.replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _cells(line):
    for mark in (";", "\t"):
        if mark in line:
            return [c.strip() for c in line.split(mark)]
    if line.count(",") >= 2 and not re.search(r"\d,\d+\s+\S*\d,\d", line):     # virgülle ayrılmış; ondalık virgül değil
        return [c.strip() for c in line.split(",")]
    return line.split()


def read_points(path, order="auto"):
    """NCN, TXT ya da CSV nokta listesi: nokta, kot ve kod sütunlu tablo. Satır: ad, iki koordinat, isteğe bağlı kot ve kod."""
    rows, bad = [], []
    for n, line in enumerate(_text(path).splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("#", "//", "*")):
            continue
        c = _cells(line)
        a, b = (_num(c[1]), _num(c[2])) if len(c) >= 3 else (None, None)
        if a is None or b is None:
            bad.append(n)
            continue
        z = _num(c[3]) if len(c) > 3 else None
        rows.append((c[0], a, b, z, " ".join(c[4 if z is not None else 3:]).strip()))
    if not rows:
        raise PaftaError(f"{Path(path).name} içinde “ad, koordinat, koordinat” biçiminde satır yok.")
    if len(bad) > 1 or (bad and bad[0] != 1):                  # ilk satır başlık olabilir
        raise PaftaError(f"{Path(path).name}: {', '.join(map(str, bad[:8]))}. satırlar okunamadı. Hiçbir nokta alınmadı.")
    a, b = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    if order == "auto":
        order = guess(a, b)
    y, x = (a, b) if order == "yx" else (b, a)
    z = np.array([np.nan if r[3] is None else r[3] for r in rows])
    geo = shapely.points(np.column_stack([y, x, z])) if np.isfinite(z).all() else shapely.points(y, x)
    return gpd.GeoDataFrame({"nokta": pd.array([r[0] for r in rows], dtype="string"), "kot": z, "kod": pd.array([r[4] or None for r in rows], dtype="string")}, geometry=geo)


def guess(a, b):
    """Hangi sütun yukarı değer? Türkiye'de yukarı değer 3,9-4,7 milyon, sağa değer 1 milyondan küçük ya da dilim numaralıdır."""
    north = lambda v: bool(((v > 3.9e6) & (v < 4.8e6)).all())
    if north(b) and not north(a):
        return "yx"
    if north(a) and not north(b):
        return "xy"
    raise PaftaError("Sütunların hangisinin Y (sağa), hangisinin X (yukarı) olduğu değerlerden anlaşılamadı. Sırayı kendin seç.")


def write_points(layer, path, name=None, code=None, height=None, order="yx", digits=3):
    """Nokta katmanını NCN ya da metin olarak yazar; yazılan nokta sayısı."""
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if not len(g) or not (g.geom_type == "Point").all():
        raise PaftaError("Nokta listesi için nokta katmanı seç.")
    if g.crs is not None and g.crs.is_geographic:
        raise PaftaError("Katman derece birimindedir. Önce metre birimli bir sisteme (örneğin TUREF / TM30) dönüştür.")
    names = g[name].astype("string").fillna("").tolist() if name else [str(i + 1) for i in range(len(g))]
    names = [re.sub(r"\s+", "_", n.strip()) or str(i + 1) for i, n in enumerate(names)]
    twice = pd.Series(names)[pd.Series(names).duplicated()].unique()
    if len(twice):
        raise PaftaError(f"Aynı ada sahip noktalar var: {', '.join(twice[:5])}")
    z = pd.to_numeric(g[height], errors="coerce").to_numpy("float64", na_value=np.nan) if height else shapely.get_z(g.geometry.values)
    codes = g[code].astype("string").fillna("").tolist() if code else [""] * len(g)
    wide = max(8, *(len(n) for n in names)) + 2
    out = []
    for n, x, y, h, k in zip(names, g.geometry.x, g.geometry.y, z, codes):
        a, b = (x, y) if order == "yx" else (y, x)
        out.append(f"{n:<{wide}}{a:>15.{digits}f}{b:>15.{digits}f}{0 if not np.isfinite(h) else h:>12.{digits}f}  {re.sub(chr(92) + 's+', '_', k.strip())}".rstrip())
    try:
        Path(path).write_text("\r\n".join(out) + "\r\n", encoding="cp1254", errors="replace", newline="")
    except OSError as exc:
        raise PaftaError(f"Dosya yazılamadı: {exc}") from exc
    return len(out)


# --- koordinat özet çizelgesi ---------------------------------------------------
def bearing(dy, dx):
    """Açıklık açısı (semt), grad: kuzeyden saat yönüne. dy: sağa fark, dx: yukarı fark."""
    return np.degrees(np.arctan2(dy, dx)) / .9 % 400


def _metric(gdf, what="Katman"):
    if gdf.crs is None or not gdf.crs.is_projected:
        raise PaftaError(f"{what} metre birimli bir koordinat sisteminde olmalı (örneğin TUREF / TM30).")
    if gdf.crs.to_epsg() == 3857:
        raise PaftaError(f"{what} Web Mercator sisteminde; bu sistem uzunluk ve alanları büyütür. Önce TUREF / TM gibi bir sisteme dönüştür.")


def corners(layer, field=None, prefix="", first=1, digits=3):
    """Parsel köşelerini numaralar: (köşe noktaları, kenar çizelgesi). Ortak köşeler tek numara alır.

    Sıra kuzeybatıya en yakın köşeden başlar ve saat yönünde gider."""
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    if not len(g) or not g.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise PaftaError("Çizelge için alan katmanı seç.")
    _metric(g)
    names = g[field].astype("string").fillna("").tolist() if field else [str(i + 1) for i in range(len(g))]
    seen, points, rows = {}, [], []

    def number(x, y):
        key = (round(x, digits), round(y, digits))
        if key not in seen:
            seen[key] = f"{prefix}{first + len(seen)}"
            points.append((seen[key], *key))
        return seen[key]
    for name, geom in zip(names, g.geometry):
        for part in shapely.get_parts(geom):
            for n, ring in enumerate([part.exterior, *part.interiors]):
                c = shapely.get_coordinates(ring)[:-1]
                if shapely.is_ccw(ring) == (n == 0):       # dış sınır saat yönünde, boşluk ters yönde
                    c = c[::-1]
                c = np.roll(c, -int(np.argmin((c[:, 0] - c[:, 0].min()) + (c[:, 1].max() - c[:, 1]))), axis=0)
                ids = [number(*p) for p in c]
                r = np.round(c, digits)
                d = np.roll(r, -1, axis=0) - r
                for i in range(len(c)):
                    rows.append((name, ids[i], ids[(i + 1) % len(c)], r[i, 0], r[i, 1], round(float(np.hypot(*d[i])), 2), round(float(bearing(*d[i])), 4),
                                 round(geom.area, 2) if i == 0 and n == 0 else np.nan))
    table = pd.DataFrame(rows, columns=["parsel", "nokta", "sonraki", "Y", "X", "kenar_m", "semt_grad", "alan_m2"])
    for c in ("parsel", "nokta", "sonraki"):
        table[c] = table[c].astype("string")
    out = gpd.GeoDataFrame({"nokta": pd.array([p[0] for p in points], dtype="string"), "Y": [p[1] for p in points], "X": [p[2] for p in points]},
                           geometry=shapely.points([p[1:] for p in points]), crs=g.crs)
    return out, table


# --- ortak noktalarla dönüşüm ---------------------------------------------------
class Fit:
    """En küçük karelerle iki boyutlu dönüşüm."""

    def __init__(self, src, dst, method="benzerlik"):
        src, dst = np.asarray(src, float), np.asarray(dst, float)
        need = {"benzerlik": 2, "afin": 3, "öteleme": 1}[method]
        if len(src) < need:
            raise PaftaError(f"Bu yöntem en az {need} ortak nokta ister; {len(src)} bulundu.")
        self.method, self.c0, self.c1 = method, src.mean(0), dst.mean(0)
        s, d = src - self.c0, dst - self.c1
        size = max(1e-9, float(np.abs(s).max()))
        x, y, o, i = s[:, 0] / size, s[:, 1] / size, np.zeros(len(s)), np.ones(len(s))
        if method == "benzerlik":
            A = np.vstack([np.column_stack([x, -y, i, o]), np.column_stack([y, x, o, i])])
        elif method == "afin":
            A = np.vstack([np.column_stack([x, y, i, o, o, o]), np.column_stack([o, o, o, x, y, i])])
        else:
            A = np.vstack([np.column_stack([i, o]), np.column_stack([o, i])])
        L = np.r_[d[:, 0], d[:, 1]] if method != "öteleme" else np.r_[(d - s)[:, 0], (d - s)[:, 1]]
        p, _, rank, _ = np.linalg.lstsq(A, L, rcond=None)
        if rank < A.shape[1]:
            raise PaftaError("Ortak noktalar aynı yerde ya da aynı doğru üzerinde; dönüşüm hesaplanamaz.")
        if method == "benzerlik":
            self.m = np.array([[p[0], -p[1]], [p[1], p[0]]]) / size
            t = p[2:]
        elif method == "afin":
            self.m = np.array([p[0:2], p[3:5]]) / size
            t = p[[2, 5]]
        else:
            self.m, t = np.eye(2), p
        self.t = t + self.c1
        self.v = self(src) - dst                                    # artıklar
        self.f = 2 * len(src) - A.shape[1]
        self.m0 = float(np.sqrt((self.v ** 2).sum() / self.f)) if self.f > 0 else None
        free = 1 - np.einsum("ij,ji->i", A, np.linalg.pinv(A))      # artıkların serbestliği
        self.free = np.clip(free, 0, 1).reshape(2, -1).T

    def __call__(self, xy):
        return (np.asarray(xy, float) - self.c0) @ self.m.T + self.t

    def suspects(self, alpha=.05):
        """Uyuşumsuz noktalar: Pope (tau) testi, %95 güven."""
        n = len(self.v)
        if self.m0 is None or self.f < 2 or self.m0 < 1e-9:
            return np.zeros(n, bool), np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(self.free > 1e-6, np.abs(self.v) / (self.m0 * np.sqrt(self.free)), 0).max(1)
        t = stats.t.ppf(1 - alpha / (4 * n), self.f - 1)
        limit = t * math.sqrt(self.f) / math.sqrt(self.f - 1 + t * t)
        return w > limit, w / limit

    def summary(self):
        """[(ad, değer, birim)]"""
        sx, sy = np.hypot(*self.m[:, 0]), np.hypot(*self.m[:, 1])
        turn = math.degrees(math.atan2(self.m[1, 0], self.m[0, 0])) / .9
        shift = self.t - self.c0
        out = [("Ortak nokta", float(len(self.v)), ""), ("Ağırlık merkezinde Y ötelemesi", shift[0], "m"), ("Ağırlık merkezinde X ötelemesi", shift[1], "m")]
        if self.method != "öteleme":
            out += [("Dönüklük", turn, "grad")] + ([("Ölçek farkı", (sx - 1) * 1e6, "ppm")] if self.method == "benzerlik" else [
                ("Y yönünde ölçek farkı", (sx - 1) * 1e6, "ppm"), ("X yönünde ölçek farkı", (sy - 1) * 1e6, "ppm")])
        if self.m0 is not None:
            out.append(("Birim ölçünün ortalama hatası (m0)", self.m0 * 100, "cm"))
        return out


def _named(layer, field):
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if not len(g) or not (g.geom_type == "Point").all():
        raise PaftaError(f"{layer.name}: ortak noktalar nokta katmanı olmalı.")
    _metric(g, layer.name)
    names = g[field].astype("string").str.strip()
    twice = names[names.duplicated() & names.notna()].unique()
    if len(twice):
        raise PaftaError(f"{layer.name} içinde aynı ada sahip noktalar var: {', '.join(twice[:5])}")
    return dict(zip(names, np.column_stack([g.geometry.x, g.geometry.y]))), g.crs


def match(old, old_field, new, new_field, method="benzerlik", skip=""):
    """Adları eşleşen noktalardan dönüşüm: (Fit, artık tablosu, hedef sistem)."""
    a, _ = _named(old, old_field)
    b, crs = _named(new, new_field)
    out = {s.strip() for s in str(skip or "").replace(";", ",").split(",") if s.strip()}
    names = [n for n in a if n in b]
    unknown = out - set(names)
    if unknown:
        raise PaftaError(f"Dışarıda bırakılacak nokta ortak noktalar arasında yok: {', '.join(sorted(unknown))}")
    used = [n for n in names if n not in out]
    if not used:
        raise PaftaError("İki katmanda aynı adı taşıyan nokta yok.")
    fit = Fit([a[n] for n in used], [b[n] for n in used], method)
    bad, ratio = fit.suspects()
    rows = [(n, True, *(v * 100), math.hypot(*v) * 100, r, "uyuşumsuz" if s else "uygun") for n, v, r, s in zip(used, fit.v, ratio, bad)]
    for n in names:
        if n in out:                                               # dışarıda bırakılan noktalar denetim noktası olur
            v = fit([a[n]])[0] - b[n]
            rows.append((n, False, *(v * 100), math.hypot(*v) * 100, np.nan, "hesaba katılmadı"))
    table = pd.DataFrame(rows, columns=["nokta", "kullanıldı", "vY_cm", "vX_cm", "vektör_cm", "test_oranı", "durum"])
    table["nokta"], table["durum"] = table["nokta"].astype("string"), table["durum"].astype("string")
    return fit, table, crs


def apply(fit, layer, crs):
    """Katmanı dönüştürür; kotlar değişmez."""
    g = layer.subset().copy()
    _metric(g, layer.name)
    z = shapely.has_z(g.geometry.values).any()

    def move(c):
        out = c.copy()
        out[:, :2] = fit(c[:, :2])
        return out
    g = g.set_geometry(gpd.GeoSeries(shapely.transform(g.geometry.values, move, include_z=bool(z)), index=g.index, crs=crs))
    return g


# --- ifraz ----------------------------------------------------------------------
CUTS = ["Yola dik (cepheler yolda)", "En uzun kenara dik", "En uzun kenara paralel", "En kısa kenara paralel"]


def targets(text, total):
    """“500; 750; kalan”, “4 eşit” ya da “500 m2'lik” yazımından alan listesi."""
    t = str(text).strip().lower().replace("m²", "").replace("m2", "")
    m = re.fullmatch(r"(\d+)\s*(eşit|esit)(\s*parça)?", t)
    if m:
        n = int(m[1])
        if not 2 <= n <= 500:
            raise PaftaError("Parça sayısı 2 ile 500 arasında olmalı.")
        return [total / n] * n
    parts = [p.strip() for p in re.split(r"[;\n]+", t) if p.strip()]
    rest = [i for i, p in enumerate(parts) if p == "kalan"]
    values = [None if p == "kalan" else _num(p) for p in parts]
    if not parts or len(rest) > 1 or any(v is None or v <= 0 for i, v in enumerate(values) if i not in rest):
        raise PaftaError("Alanları noktalı virgülle yaz. Örnek: 500; 750; kalan ya da 4 eşit")
    done = sum(v for v in values if v is not None)
    left = total - done
    if rest:
        if left <= .005:
            raise PaftaError(f"İstenen alanlar ({done:,.2f} m²) parselden ({total:,.2f} m²) büyük ya da ona eşit; kalan parça olmaz.".replace(",", "."))
        values[rest[0]] = left
    elif left < -.005:
        raise PaftaError(f"İstenen alanların toplamı {-left:.2f} m² fazla.")
    elif left > .005:
        values.append(left)
    return values


def _edges(poly):
    c = shapely.get_coordinates(poly.exterior)
    return [(c[i], c[i + 1]) for i in range(len(c) - 1) if np.hypot(*(c[i + 1] - c[i])) > 1e-6]


def divide(poly, areas, how=CUTS[0], road=None, flip=False):
    """Parseli paralel çizgilerle istenen alanlara böler. Alanlar 0,1 mm²'ye kadar tutturulur."""
    if poly.geom_type == "MultiPolygon" and len(poly.geoms) == 1:
        poly = poly.geoms[0]
    if poly.geom_type != "Polygon" or not poly.is_valid:
        raise PaftaError("Bölünecek parsel tek parça ve geçerli bir alan olmalı.")
    if abs(sum(areas) - poly.area) > .01:
        raise PaftaError("Alanların toplamı parselin alanına eşit değil.")
    poly = shapely.force_2d(poly)
    edges = _edges(poly)
    size = lambda e: float(np.hypot(*(e[1] - e[0])))
    if how == CUTS[0]:
        if road is None:
            raise PaftaError("Yola dik bölmek için yol katmanını seç.")
        near = lambda e: (round(shapely.distance(shapely.points((e[0] + e[1]) / 2), road), 2), -size(e))
        edge = min([e for e in edges if size(e) > .05 * max(map(size, edges))], key=near)
    else:
        edge = (min if how == CUTS[3] else max)(edges, key=size)
    d = edge[1] - edge[0]
    turn = -math.degrees(math.atan2(d[1], d[0])) + (0 if how in CUTS[:2] else 90)      # kesme çizgileri dikey olacak biçimde çevir
    pivot = tuple(edge[0])
    flat = affinity.rotate(poly, turn, origin=pivot)
    if flip:
        areas = areas[::-1]
    x0, y0, x1, y1 = flat.bounds
    left = lambda x: flat.intersection(shapely.box(x0 - 1, y0 - 1, x, y1 + 1))
    cuts, done = [x0 - 1], 0.0
    for a in areas[:-1]:
        done += a
        lo, hi = cuts[-1], x1
        for _ in range(200):
            mid = (lo + hi) / 2
            if left(mid).area < done:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-9:
                break
        cuts.append((lo + hi) / 2)
    cuts.append(x1 + 1)
    out = [affinity.rotate(flat.intersection(shapely.box(a, y0 - 1, b, y1 + 1)), -turn, origin=pivot) for a, b in zip(cuts, cuts[1:])]
    out = [shapely.make_valid(g) if not g.is_valid else g for g in out]
    out = [g if g.geom_type in ("Polygon", "MultiPolygon") else shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon"]) for g in out]
    return out[::-1] if flip else out


def split_layer(layer, text, how=CUTS[0], road=None, field=None, flip=False):
    """Katmandaki (seçiliyse seçili) her parseli böler; öznitelikler yeni parçalara geçer."""
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    if not len(g):
        raise PaftaError("Bölünecek parsel yok.")
    _metric(g, layer.name)
    way = None
    if road is not None:
        r = road.subset()
        r = r[r.geometry.notna()].to_crs(g.crs)
        if len(r):
            way = shapely.union_all(r.geometry.values)
    rows, geoms = [], []
    for i, geom in enumerate(g.geometry):
        parts = divide(geom, targets(text, geom.area), how, way, flip)
        for n, p in enumerate(parts, 1):
            base = str(g[field].iat[i]) if field else str(i + 1)
            rows.append((i, f"{base}-{n}", round(p.area, 2), round(geom.area, 2), len(shapely.get_parts(p))))
            geoms.append(p)
    new = g.drop(columns=g.geometry.name).iloc[[r[0] for r in rows]].reset_index(drop=True)
    for c, k in (("yeni_parsel", 1), ("yeni_alan", 2), ("eski_alan", 3), ("parça", 4)):
        new[c] = [r[k] for r in rows]
    new["yeni_parsel"] = new["yeni_parsel"].astype("string")
    return gpd.GeoDataFrame(new, geometry=geoms, crs=g.crs)


# --- tevhid ve paralel ----------------------------------------------------------
def merge_parcels(layer, field=None, new=""):
    """Bitişik parselleri birleştirir: (tek satırlık katman verisi, alan çizelgesi). Öznitelikler en büyük parselden gelir."""
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    _metric(g, layer.name)
    if len(g) < 2:
        raise PaftaError("Birleştirmek için en az iki parsel seç.")
    whole = shapely.force_2d(shapely.union_all(g.geometry.values))
    if whole.geom_type != "Polygon":
        near = shapely.force_2d(shapely.union_all(g.geometry.values, grid_size=.002))
        whole = near if near.geom_type == "Polygon" else whole
    if whole.geom_type != "Polygon":
        raise PaftaError(f"Parseller bitişik değil; {len(shapely.get_parts(whole))} ayrı parça oluşuyor.")
    names = g[field].astype("string").fillna("").tolist() if field else [str(i + 1) for i in range(len(g))]
    area = np.round(g.area.to_numpy(), 2)
    row = g.iloc[[int(area.argmax())]].drop(columns=g.geometry.name).reset_index(drop=True)
    row["yeni_parsel"], row["yeni_alan"] = pd.array([new or "+".join(names)], dtype="string"), [round(whole.area, 2)]
    lost = round(float(area.sum()) - round(whole.area, 2), 2)
    table = pd.DataFrame({"parsel": pd.array([*names, "Toplam", "Birleşen parsel", "Fark"], dtype="string"), "alan_m2": [*area, round(float(area.sum()), 2), round(whole.area, 2), lost]})
    return gpd.GeoDataFrame(row, geometry=[whole], crs=g.crs), table


PARALLEL = {"Sağ (alanda dışarı)": "right", "Sol (alanda içeri)": "left", "İki yan": "both"}


def parallel(layer, distance, side="right", count=1):
    """Paralel çizgiler; köşeler sivri birleşir."""
    if distance <= 0:
        raise PaftaError("Uzaklık sıfırdan büyük olmalı.")
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if not len(g) or (shapely.get_dimensions(g.geometry.values) == 0).any():
        raise PaftaError("Paralel çizmek için çizgi ya da alan katmanı seç.")
    _metric(g, layer.name)
    rows, out = [], []
    for i, geom in enumerate(shapely.force_2d(g.geometry.values)):
        for k in range(1, count + 1):
            for sign, name in ((-1, "right"), (1, "left")):
                if side not in (name, "both"):
                    continue
                if shapely.get_dimensions(geom) == 2:
                    new = shapely.boundary(shapely.buffer(geom, -sign * distance * k, join_style="mitre", mitre_limit=10))
                else:
                    new = shapely.offset_curve(geom, sign * distance * k, join_style="mitre", mitre_limit=10)
                for part in shapely.get_parts(new):
                    if not part.is_empty and part.length > 0:
                        rows.append((i, -sign * distance * k))
                        out.append(shapely.LineString(shapely.get_coordinates(part)))
    if not out:
        raise PaftaError("Bu uzaklıkta paralel çizilemiyor; alanın içine sığmıyor.")
    data = g.drop(columns=g.geometry.name).iloc[[r[0] for r in rows]].reset_index(drop=True)
    data["paralel_m"] = [r[1] for r in rows]
    return gpd.GeoDataFrame(data, geometry=out, crs=g.crs)
