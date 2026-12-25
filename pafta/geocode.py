"""Adres eşleme: kullanıcının kendi adres noktaları ya da kapı numarası aralıklı yol katmanıyla, internetsiz."""
import json
import re
import threading
import time
import urllib.parse
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix

from . import __version__, core, network
from .core import PaftaError

# Kısaltma -> ortak yazım. Tür sözcükleri eşleşmeyi az etkiler, çünkü adreslerde sık atlanır.
KINDS = {}
for _word, _forms in {"mahalle": "mah mh mahalle mahallesi", "cadde": "cad cd cadde caddesi", "sokak": "sok sk sokak sokagi",
                      "bulvar": "blv bul bulv bulvar bulvari", "meydan": "mey meydan meydani", "yol": "yolu", "site": "sit site sitesi",
                      "koy": "koy koyu", "apartman": "apt ap apartman apartmani"}.items():
    KINDS.update({f: _word for f in _forms.split()})
STREET = ("cadde", "sokak", "bulvar", "meydan", "yol")
ALIASES = {"gmk": ["gazi", "mustafa", "kemal"]}
NUMBER = re.compile(r"\b(?:kapi\s*)?(?:no|numara)\b\s*[:.\-]?\s*(\d+)(?:\s*[/\-]\s*\w+|[a-z]\b)?")
SKIP = re.compile(r"\b(?:kat|daire|blok|posta kodu|pk)\b\s*[:.]?\s*\w+|\b[dk]\b\s*[:.]?\s*\d+")
MATCH, TIE = 0.75, 0.02


def words(text):
    text = core.fold(str(text)).replace("'", "").replace("’", "")
    out = []
    for w in re.findall(r"[a-z]+|\d+", text):
        out += ALIASES.get(w, [KINDS.get(w, w)])
    return out


def parse(text):
    """Adres metni -> (sözcükler, kapı numarası)."""
    t = core.fold(str(text))
    number = None
    m = NUMBER.search(t)
    if m:
        number = int(m[1])
        t = t[:m.start()] + " " + t[m.end():]
    t = SKIP.sub(" ", t)
    w = words(t)
    if number is None:      # "Atatürk Cad. 12": yol türünden hemen sonra gelen sayı
        for i in range(len(w) - 1, 0, -1):
            if w[i].isdigit() and len(w[i]) < 5 and w[i - 1] in STREET:
                number = int(w.pop(i))
                break
    return w, number


def _grams(token):
    t = f"^{token}$"
    return {t[i:i + 2] for i in range(len(t) - 1)}


class Vocabulary:
    """Yer verisindeki sözcükler; yazım hatalarına dayanıklı benzerlik."""

    def __init__(self, tokens):
        self.index = {t: i for i, t in enumerate(tokens)}
        grams = [_grams(t) for t in tokens]
        self.gram = {g: i for i, g in enumerate(sorted(set().union(*grams)))} if grams else {}
        rows = np.repeat(np.arange(len(tokens)), [len(g) for g in grams])
        cols = [self.gram[x] for g in grams for x in g]
        self.m = csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(tokens), max(1, len(self.gram))))
        self.size = np.array([len(g) for g in grams], float)
        self.digit = np.array([t.isdigit() for t in tokens], bool)
        self.cache = {}

    def close(self, token):
        if token not in self.cache:
            out = np.zeros(len(self.index))
            if len(token) >= 4 and not token.isdigit() and token not in KINDS.values():
                mine = _grams(token)
                v = np.zeros(max(1, len(self.gram)))
                v[[self.gram[g] for g in mine if g in self.gram]] = 1
                out = 2 * (self.m @ v) / (self.size + len(mine))     # Dice benzerliği
                out[(out < 0.6) | self.digit] = 0
            if token in self.index:
                out[self.index[token]] = 1
            if len(self.cache) > 20000:
                self.cache.clear()
            self.cache[token] = out
        return self.cache[token]


class Locator:
    """Yol adı ve bölge adları (mahalle, ilçe, il) aynı olan kayıtları gruplar; önce grup, sonra kapı numarası bulunur."""

    def __init__(self, gdf, street, zones=(), number=None, ranges=None):
        self.gdf, self.number, self.ranges = gdf.reset_index(drop=True), None, None
        if gdf.crs is None:
            raise PaftaError("Yer verisinin koordinat sistemi tanımlı olmalı.")
        zones = [z for z in zones if z]
        cols = [street, *zones]
        text = self.gdf[cols].astype("string").fillna("")
        _, first, codes = np.unique(text.agg("\x1f".join, axis=1).to_numpy(str), return_index=True, return_inverse=True)
        self.group = codes
        self.parts = [[words(v) for v in text[c].iloc[first]] for c in cols]
        self.vocab = Vocabulary(sorted({t for p in self.parts for w in p for t in w}))
        self.mats = []
        for p in self.parts:
            rows, col, val = [], [], []
            for i, w in enumerate(p):
                weight = {t: 0.15 if t in KINDS.values() else 1.0 for t in w}
                total = sum(weight.values())
                for t, x in weight.items():
                    rows.append(i), col.append(self.vocab.index[t]), val.append(x / total)
            self.mats.append(csr_matrix((val, (rows, col)), shape=(len(first), len(self.vocab.index))))
        self.has = [np.array([bool(w) for w in p]) for p in self.parts]
        self.count = np.array([sum(t not in KINDS.values() for t in w) for w in self.parts[0]])
        order = np.argsort(codes, kind="stable")
        self.members = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
        self.label = text.iloc[first].agg(lambda r: ", ".join(v for v in r if v), axis=1).tolist()
        if number:
            digits = self.gdf[number].astype("string").str.extract(r"(\d+)")[0]
            self.number = pd.to_numeric(digits).to_numpy("float64", na_value=np.nan)
        if ranges:
            self.ranges = np.column_stack([pd.to_numeric(self.gdf[r], errors="coerce").to_numpy("float64", na_value=np.nan)
                                           if r else np.full(len(self.gdf), np.nan) for r in ranges])
        self.work = network.work_crs(self.gdf)
        self.geo = self.gdf.geometry.to_crs(self.work).values

    def find(self, text):
        """(durum, puan, eşleşen adres, nokta)"""
        tokens, number = parse(text)
        if not tokens:
            return "Bulunamadı", 0.0, "", None
        near = np.max([self.vocab.close(t) for t in set(tokens)], 0)
        street = self.mats[0] @ near
        score, total = 0.6 * street, np.full(len(street), 0.6)
        for m, has in zip(self.mats[1:], self.has[1:]):
            share = 0.25 / (len(self.mats) - 1)
            score += share * (m @ near)
            total += share * has
        base = score / total
        base[street < 0.55] = 0
        # Eşit puanda adı daha uzun (daha belirli) olan yol öndedir: "Yeni Cumhuriyet" > "Cumhuriyet"
        rank = base + 0.021 * np.minimum(self.count, 5) * (street > 0.85)
        top = int(np.argmax(rank))
        if base[top] < 0.5:
            return "Bulunamadı", round(100 * float(base[top]), 1), "", None
        rivals = np.flatnonzero(rank >= rank[top] - TIE)
        found = [(self._place(i, number), i) for i in rivals[:50]]
        # Aynı puanlı yollardan kapı numarası tutan tek bir yol varsa odur
        exact = [f for f in found if f[0][1] == 1.0]
        if number is not None and exact:
            found = exact
        (point, sure, note), top = max(found, key=lambda f: (f[0][1], rank[f[1]]))
        places = [f[0][0] for f in found if f[0][0] is not None]
        spread = max((point.distance(p) for p in places), default=0) if point is not None else 0
        final = round(100 * float(base[top]) * (0.85 + 0.15 * sure if number is not None else 1.0), 1)
        state = "Belirsiz" if len(found) > 1 and spread > 100 else "Eşleşti" if final >= 100 * MATCH else "Zayıf"
        return state, final, self.label[top] + note, point

    def _place(self, group, number):
        """Grubun noktası, kapı numarası kesinliği (0-1) ve açıklama."""
        rows = self.members[group]
        geo = self.geo[rows]
        ok = ~(shapely.is_missing(geo) | shapely.is_empty(geo))
        rows, geo = rows[ok], geo[ok]
        if not len(rows):
            return None, 0.0, ""
        if number is not None and self.ranges is not None:
            hit = self._along(rows, geo, number)
            if hit is not None:
                return hit, 1.0, f" No: {number}"
        elif number is not None and self.number is not None and np.isfinite(self.number[rows]).any():
            gap = np.abs(self.number[rows] - number)
            k = int(np.nanargmin(gap))
            p = geo[k] if geo[k].geom_type == "Point" else geo[k].representative_point()
            if gap[k] == 0:
                return p, 1.0, f" No: {number}"
            if gap[k] <= 10:
                return p, 0.5, f" No: {self.number[rows[k]]:.0f} (en yakın numara)"
        if shapely.get_dimensions(geo).max() == 0:
            c = shapely.get_coordinates(shapely.centroid(geo))
            k = int(np.argmin(np.hypot(*(c - c.mean(0)).T)))       # ortadaki gerçek kayıt
            return shapely.Point(c[k]), 0.0, " (yol ortası)"
        k = int(np.argmax(shapely.length(geo)))
        p = geo[k].interpolate(0.5, True) if "Line" in geo[k].geom_type else geo[k].representative_point()
        return p, 0.0, " (yol ortası)"

    def _along(self, rows, geo, number):
        """Kapı numarası aralığından yol boyunca konum; tek ve çift numaralar kendi yanına düşer."""
        for strict in (True, False):
            for side, (a, b) in ((1, (0, 1)), (-1, (2, 3))):
                lo, hi = self.ranges[rows, a], self.ranges[rows, b]
                with np.errstate(invalid="ignore"):
                    ok = (np.minimum(lo, hi) <= number) & (number <= np.maximum(lo, hi))
                    if strict:
                        ok &= lo % 2 == number % 2
                if not ok.any():
                    continue
                k = int(np.flatnonzero(ok)[0])
                line = shapely.line_merge(geo[k])
                line = max(shapely.get_parts(line), key=lambda g: g.length)
                t = 0.5 if hi[k] == lo[k] else (number - lo[k]) / (hi[k] - lo[k])
                t = min(max(t, 0.02), 0.98) * line.length
                p, q = line.interpolate(max(t - 0.5, 0)), line.interpolate(min(t + 0.5, line.length))
                dx, dy = q.x - p.x, q.y - p.y
                n = np.hypot(dx, dy) or 1
                at = line.interpolate(t)
                return shapely.Point(at.x - side * 5 * dy / n, at.y + side * 5 * dx / n)     # yolun soluna (+) ya da sağına 5 m
        return None


def match(table, fields, locator):
    """Tablodaki adresleri eşler: (bulunanlar, bulunamayanlar)."""
    fields = [f for f in fields if f]
    text = table[fields].astype("string").fillna("").agg(" ".join, axis=1)
    cache = {}
    out = [cache[t] if t in cache else cache.setdefault(t, locator.find(t)) for t in text]
    return _split(table, out, locator.work, locator.gdf.crs)


def _split(table, out, crs, target):
    state, score, label, geo = zip(*out) if out else ((), (), (), ())
    d = pd.DataFrame(table.drop(columns=table.geometry.name) if isinstance(table, gpd.GeoDataFrame) and table._geometry_column_name in table
                     else table).reset_index(drop=True)
    for c, v in (("eşleşme", state), ("puan", score), ("bulunan_adres", label)):
        d[c] = list(v)
    ok = np.array([g is not None for g in geo], bool)
    good = gpd.GeoDataFrame(d[ok].reset_index(drop=True), geometry=[g for g in geo if g is not None], crs=crs).to_crs(target)
    return good, d[~ok].reset_index(drop=True)


def nearest_address(points, locator, limit):
    """Ters adres eşleme: her noktaya en yakın kaydın adresi."""
    p = network.points_of(points, locator.work)
    ok = np.flatnonzero(~(shapely.is_missing(locator.geo) | shapely.is_empty(locator.geo)))
    if limit <= 0:
        raise PaftaError("En fazla uzaklık sıfırdan büyük olmalı.")
    (i, j), far = shapely.STRtree(locator.geo[ok]).query_nearest(p, max_distance=limit, return_distance=True, all_matches=False)
    text, dist = np.full(len(p), None, object), np.full(len(p), np.nan)
    for a, b, f in zip(i, ok[j], far):
        n = f" No: {locator.number[b]:.0f}" if locator.number is not None and np.isfinite(locator.number[b]) else ""
        text[a], dist[a] = locator.label[locator.group[b]] + n, f
    return points.reset_index(drop=True).assign(adres=text, adres_uzaklığı_m=dist)


# --- çevrimiçi -----------------------------------------------------------------
_gate, _last = threading.Lock(), [0.0]


SERVER = "https://nominatim.openstreetmap.org"


def search(text, server=SERVER, most=8, gap=1.0):
    """Tek bir yer adını arar: [(ad, (batı, güney, doğu, kuzey))]. Yalnızca kullanıcı Enter'a basınca çağrılır."""
    if not server.startswith(("https://", "http://")):
        raise PaftaError("Sunucu adresi https:// ile başlamalı.")
    url = f"{server.rstrip('/')}/search?" + urllib.parse.urlencode({"q": text, "format": "jsonv2", "limit": most, "accept-language": "tr"})
    with _gate:
        time.sleep(max(0.0, _last[0] + gap - time.monotonic()))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": f"Pafta/{__version__}"}), timeout=20) as r:
                hits = json.load(r)
            out = []
            for h in hits:
                s, n, w, e = map(float, h["boundingbox"])
                out.append((str(h.get("display_name", text)), (w, s, e, n)))
            return out
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise PaftaError(f"Yer arama sunucusuna ulaşılamadı: {exc}") from exc
        finally:
            _last[0] = time.monotonic()


def online(table, fields, server, most=200, gap=1.0):
    """Nominatim uyumlu sunucu. OSM'nin genel sunucusu saniyede tek istek ister; adres başına en az `gap` saniye beklenir."""
    fields = [f for f in fields if f]
    text = table[fields].astype("string").fillna("").agg(" ".join, axis=1).str.strip()
    if text.nunique() > most:
        raise PaftaError(f"Tek seferde en fazla {most} farklı adres sorulabilir; bu tabloda {text.nunique()} var. "
                         "Çok sayıda adres için kendi yer verinle “Adres eşle” aracını kullan.")
    server = server.strip().rstrip("/")
    if not server.startswith(("https://", "http://")):
        raise PaftaError("Sunucu adresi https:// ile başlamalı.")
    cache = {}
    for t in text:
        if t in cache:
            continue
        cache[t] = ("Bulunamadı", 0.0, "", None)
        if not t:
            continue
        url = f"{server}/search?" + urllib.parse.urlencode({"q": t, "format": "jsonv2", "limit": 1, "accept-language": "tr"})
        with _gate:
            time.sleep(max(0.0, _last[0] + gap - time.monotonic()))
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": f"Pafta/{__version__}"}), timeout=30) as r:
                    hits = json.load(r)
                if hits:
                    h = hits[0]
                    cache[t] = ("Eşleşti", round(100 * float(h.get("importance") or 0), 1), str(h.get("display_name", "")),
                                shapely.Point(float(h["lon"]), float(h["lat"])))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise PaftaError(f"Adres sunucusu yanıt vermedi: {exc}") from exc
            finally:
                _last[0] = time.monotonic()
    return _split(table, [cache[t] for t in text], 4326, 4326)
