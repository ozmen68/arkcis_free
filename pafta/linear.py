"""Doğrusal referans: ölçülü yollar (kilometraj), kalibrasyon, olaylar.

Yol ölçüsü öznitelikte, METIN alanında saklanır: her parça için "oran:ölçü;oran:ölçü", parçalar "|" ile ayrılır.
Oran parçanın başından itibaren uzunluk payıdır; bu yüzden ölçü biçim ve koordinat değişiminde kaybolmaz.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from .core import PaftaError
from .network import work_crs

MARKS = "ölçü_tablosu"
EPS = 1e-6
CORNERS = {"Çizim yönü": None, "Güneybatı": (0, 0), "Kuzeybatı": (0, 1), "Güneydoğu": (1, 0), "Kuzeydoğu": (1, 1)}


def key_of(value):
    """Eşleştirme anahtarı: 5, 5.0 ve "5" aynı yoldur."""
    if value is None or value is pd.NA or value != value:
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(value).strip()


def numbers(gdf, field, what):
    out = pd.to_numeric(gdf[field], errors="coerce").to_numpy("float64", na_value=np.nan)
    if not np.isfinite(out).any():
        raise PaftaError(f"{what} alanında sayı yok: {field}")
    return out


def _along(coords):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(coords, axis=0).T))])


class Part:
    """Tek parça çizgi: köşeler, baştan uzaklıklar ve ölçüler."""

    def __init__(self, coords, share=None, value=None, measures=None):
        self.xy = np.asarray(coords, float)
        self.d = _along(self.xy)
        self.length = self.d[-1]
        if measures is not None:
            self.m = np.asarray(measures, float)
            return
        at = np.asarray(share) * self.length
        extra = at[np.abs(at[:, None] - self.d[None]).min(1) > EPS]     # ara kalibrasyon noktaları köşe olur
        if len(extra):
            d = np.unique(np.concatenate([self.d, extra]))
            self.xy = np.column_stack([np.interp(d, self.d, self.xy[:, i]) for i in (0, 1)])
            self.d = d
        self.m = np.interp(self.d, at, value)

    def text(self):
        """Düz giden ara köşeleri atarak ölçü tablosu."""
        keep = [0]
        for i in range(1, len(self.d) - 1):
            a, b = keep[-1], i + 1
            span = self.d[b] - self.d[a]
            line = self.m[a] + (self.m[b] - self.m[a]) * ((self.d[i] - self.d[a]) / span if span else 0)
            if abs(line - self.m[i]) > 1e-6 * max(1, abs(self.m[i])):
                keep.append(i)
        keep.append(len(self.d) - 1)
        return ";".join(f"{self.d[i] / (self.length or 1):.9g}:{self.m[i]:.10g}" for i in keep)

    def at(self, m):
        """Ölçünün parça üzerindeki uzaklığı; yoksa None. Ölçü birden çok yerdeyse ilki."""
        lo, hi = np.minimum(self.m[:-1], self.m[1:]), np.maximum(self.m[:-1], self.m[1:])
        tol = EPS * max(1.0, abs(m))
        hit = np.nonzero((m >= lo - tol) & (m <= hi + tol))[0]
        if not len(hit):
            return None
        i = hit[0]
        span = self.m[i + 1] - self.m[i]
        return self.d[i] + (self.d[i + 1] - self.d[i]) * (np.clip((m - self.m[i]) / span, 0, 1) if span else 0)

    def measure(self, d):
        return float(np.interp(d, self.d, self.m))

    def pieces(self, a, b):
        """[a, b] ölçü aralığına düşen uzaklık aralıkları."""
        m0, m1 = self.m[:-1], self.m[1:]
        lo, hi = np.maximum(np.minimum(m0, m1), a), np.minimum(np.maximum(m0, m1), b)
        out = []
        for i in np.nonzero(hi - lo > EPS)[0]:
            span, step = m1[i] - m0[i], self.d[i + 1] - self.d[i]
            s, e = sorted((self.d[i] + step * (lo[i] - m0[i]) / span, self.d[i] + step * (hi[i] - m0[i]) / span))
            if out and s - out[-1][1] <= EPS * 10:
                out[-1][1] = e
            else:
                out.append([s, e])
        return out

    def place(self, d, offset=0.0):
        """Noktanın konumu ve yolun oradaki yönü (birim vektör). Kaydırma: sağ artı, sol eksi."""
        i = int(np.clip(np.searchsorted(self.d, d, "right") - 1, 0, len(self.d) - 2))
        while i > 0 and self.d[i + 1] == self.d[i]:
            i -= 1
        step = self.d[i + 1] - self.d[i] or 1.0
        way = (self.xy[i + 1] - self.xy[i]) / step
        return self.xy[i] + way * (d - self.d[i]) + offset * np.array([way[1], -way[0]]), way

    def cut(self, s, e, offset=0.0):
        mid = (self.d > s + EPS) & (self.d < e - EPS)
        xy = np.vstack([self.place(s)[0], self.xy[mid], self.place(e)[0]])
        line = shapely.linestrings(xy)
        if offset:
            moved = shapely.offset_curve(line, -offset)
            line = moved if not moved.is_empty else line
        return line


class Routes:
    def __init__(self, gdf, field):
        self.crs, self.work = gdf.crs, work_crs(gdf)
        geo = shapely.force_2d(gdf.geometry.to_crs(self.work).to_numpy())
        if not len(geo) or not np.isin(shapely.get_type_id(geo[~shapely.is_missing(geo)]), (1, 5)).all():
            raise PaftaError("Yol katmanı çizgi olmalı.")
        tables = gdf[MARKS].tolist() if MARKS in gdf.columns else [None] * len(gdf)
        self.parts, self.fields = {}, field
        for g, name, table in zip(geo, gdf[field], tables):
            name = key_of(name)
            if g is None or g.is_empty or name is None:
                continue
            lines = [p for p in shapely.get_parts(g) if p.length > 0]
            if isinstance(table, str) and table.strip():
                self.parts.setdefault(name, []).extend(self._read(lines, table, name))
            else:
                start = 0.0
                for p in lines:
                    self.parts.setdefault(name, []).append(Part(shapely.get_coordinates(p), [0, 1], [start, start + p.length]))
                    start += p.length
        if not self.parts:
            raise PaftaError("Yol katmanında adı ve geometrisi olan kayıt yok.")

    @staticmethod
    def _read(lines, table, name):
        try:
            rows = [np.array([[float(x) for x in p.split(":")] for p in part.split(";")]) for part in table.split("|")]
            if len(rows) != len(lines) or any(r.shape[1] != 2 or len(r) < 2 for r in rows):
                raise ValueError
            return [Part(shapely.get_coordinates(l), r[:, 0], r[:, 1]) for l, r in zip(lines, rows)]
        except (ValueError, IndexError):
            raise PaftaError(f"“{name}” yolunun ölçü tablosu geometrisine uymuyor. Yol sonradan bölünmüş ya da birleştirilmiş; ölçüleri yeniden oluştur.") from None

    def frame(self, data=None):
        names = list(self.parts)
        rows = {self.fields: names, "başlangıç": [min(p.m.min() for p in self.parts[n]) for n in names],
                "bitiş": [max(p.m.max() for p in self.parts[n]) for n in names], "uzunluk_m": [sum(p.length for p in self.parts[n]) for n in names],
                MARKS: ["|".join(p.text() for p in self.parts[n]) for n in names]}
        return self.out(rows, [_line([shapely.linestrings(p.xy) for p in self.parts[n]]) for n in names])

    def out(self, rows, geo):
        return gpd.GeoDataFrame(rows, geometry=gpd.GeoSeries(geo, crs=self.work)).to_crs(self.crs)

    def near(self, points):
        """Her noktaya en yakın yol: (yol adı, parça, uzaklık boyunca, dik uzaklık)."""
        flat = [(n, p) for n, ps in self.parts.items() for p in ps]
        lines = np.array([shapely.linestrings(p.xy) for _, p in flat], dtype=object)
        idx, dist = shapely.STRtree(lines).query_nearest(points, return_distance=True, all_matches=False)
        pos = shapely.line_locate_point(lines[idx[1]], points[idx[0]])
        return [(*flat[k], d, off) for k, d, off in zip(idx[1], pos, dist)]


def _line(parts):
    return parts[0] if len(parts) == 1 else shapely.multilinestrings(parts)


def _chain(lines, corner):
    """Parçaları başlangıç köşesinden başlayarak sıraya ve yöne dizer."""
    merged = shapely.line_merge(shapely.multilinestrings(lines), directed=corner is None)
    lines = [shapely.get_coordinates(p) for p in shapely.get_parts(merged)]
    if corner is None:
        starts = np.array([l[0] for l in lines])
        ends = np.array([l[-1] for l in lines])
        gap = np.hypot(*(starts[:, None] - ends[None]).T).T       # kimsenin devamı olmayan parça baştadır
        np.fill_diagonal(gap, np.inf)
        first = lines.pop(int(np.argmax(gap.min(1)))) if len(lines) > 1 else lines.pop(0)
        here = first[-1]
    else:
        ends = np.array([(l[0], l[-1]) for l in lines])
        lo, hi = ends.min((0, 1)), ends.max((0, 1))
        far = np.hypot(*np.moveaxis(ends - (lo + (hi - lo) * np.array(corner)), -1, 0))
        k, side = np.unravel_index(np.argmin(far), far.shape)
        first = lines.pop(int(k))
        first = first[::-1] if side else first
        here = first[-1]
    out = [first]
    while lines:
        a = np.array([np.hypot(*(l[0] - here)) for l in lines])
        b = np.array([np.hypot(*(l[-1] - here)) for l in lines]) if corner is not None else np.full(len(lines), np.inf)
        k = int(np.argmin(np.minimum(a, b)))
        nxt = lines.pop(k)
        out.append(nxt[::-1] if b[k] < a[k] else nxt)
        here = out[-1][-1]
    return out


def create(gdf, field, how="length", start=None, end=None, scale=1.0, origin=0.0, corner=None, gaps=False):
    """Aynı adı taşıyan çizgilerden ölçülü yol. how: length (uzunluktan) ya da fields (başlangıç ve bitiş alanından)."""
    if scale <= 0:
        raise PaftaError("Ölçü katsayısı sıfırdan büyük olmalı.")
    if how == "fields" and not (start and end):
        raise PaftaError("Başlangıç ve bitiş ölçüsü alanlarını seç.")
    routes = Routes.__new__(Routes)
    routes.crs, routes.work, routes.fields, routes.parts = gdf.crs, work_crs(gdf), field, {}
    geo = shapely.force_2d(gdf.geometry.to_crs(routes.work).to_numpy())
    names = np.array([key_of(v) for v in gdf[field]], dtype=object)
    use = np.array([g is not None and not g.is_empty and n is not None for g, n in zip(geo, names)], bool)
    if not use.any():
        raise PaftaError("Adı ve geometrisi olan çizgi yok.")
    if not np.isin(shapely.get_type_id(geo[use]), (1, 5)).all():
        raise PaftaError("Yol katmanı çizgi olmalı.")
    a, b = (numbers(gdf, start, "Başlangıç"), numbers(gdf, end, "Bitiş")) if how == "fields" else (None, None)
    skipped = 0
    for name, rows in pd.Series(np.nonzero(use)[0]).groupby(names[use], sort=False):
        rows = rows.to_numpy()
        parts = []
        if how == "length":
            m, here = origin, None
            for xy in _chain([p for g in geo[rows] for p in shapely.get_parts(g) if p.length > 0] or [geo[rows[0]]], corner):
                d = _along(xy)
                if d[-1] == 0:
                    continue
                if gaps and here is not None:
                    m += np.hypot(*(xy[0] - here)) * scale
                parts.append(Part(xy, measures=m + d * scale))
                m, here = parts[-1].m[-1], xy[-1]
        else:
            for i in rows:
                lines = [p for p in shapely.get_parts(geo[i]) if p.length > 0]
                if not lines or not np.isfinite([a[i], b[i]]).all():
                    skipped += 1
                    continue
                total, done = sum(p.length for p in lines), 0.0
                for p in lines:
                    xy = shapely.get_coordinates(p)
                    d = done + _along(xy)
                    parts.append(Part(xy, measures=a[i] + (b[i] - a[i]) * d / total))
                    done = d[-1]
            parts = _join(sorted(parts, key=lambda p: p.m.min()))
        if parts:
            routes.parts[name] = parts
    if not routes.parts:
        raise PaftaError("Uzunluğu olan ya da ölçüsü dolu çizgi yok.")
    return routes.frame(), skipped


def _join(parts):
    """Ucu ve ölçüsü birbirini tutan parçaları birleştirir."""
    out = []
    for p in parts:
        q = out[-1] if out else None
        if q is not None and np.hypot(*(q.xy[-1] - p.xy[0])) < 1e-3 and abs(q.m[-1] - p.m[0]) < EPS * max(1, abs(p.m[0])):
            out[-1] = Part(np.vstack([q.xy, p.xy[1:]]), measures=np.concatenate([q.m, p.m[1:]]))
        else:
            out.append(p)
    return out


def calibrate(gdf, field, points, pfield, mfield, reach=50.0):
    """Ölçüsü bilinen noktalarla yolu yeniden ölçeklendirir. Arada doğrusal, uçlarda en yakın aralığın oranıyla."""
    routes = Routes(gdf, field)
    geo = points.geometry.to_crs(routes.work).to_numpy()
    values = numbers(points, mfield, "Ölçü")
    found, far = {}, 0
    for g, name, m in zip(geo, points[pfield], values):
        name = key_of(name)
        if g is None or g.is_empty or name not in routes.parts or not np.isfinite(m):
            far += 1
            continue
        g = g if g.geom_type == "Point" else g.representative_point()
        best = min(((shapely.linestrings(p.xy).distance(g), k) for k, p in enumerate(routes.parts[name])))
        if best[0] > reach:
            far += 1
            continue
        p = routes.parts[name][best[1]]
        found.setdefault((name, best[1]), {})[round(float(shapely.linestrings(p.xy).project(g)), 4)] = float(m)
    if not found:
        raise PaftaError(f"{reach:g} m içinde, adı yolla eşleşen ölçü noktası yok.")
    for (name, k), marks in found.items():
        p = routes.parts[name][k]
        at = np.array(sorted(marks))
        m = np.array([marks[d] for d in at])
        if len(at) == 1:
            ms = p.m + (m[0] - p.measure(at[0]))        # tek nokta: yalnızca kaydır
            routes.parts[name][k] = Part(p.xy, measures=ms)
            continue
        if not (np.all(np.diff(m) > 0) or np.all(np.diff(m) < 0)):
            raise PaftaError(f"“{name}” yolundaki ölçü noktaları sırayla artmıyor ya da azalmıyor. Noktaların değerlerini denetle.")
        r0, r1 = (m[1] - m[0]) / (at[1] - at[0]), (m[-1] - m[-2]) / (at[-1] - at[-2])
        ends = (m[0] - r0 * at[0], m[-1] + r1 * (p.length - at[-1]))
        d, v = np.concatenate([[0], at, [p.length]]), np.concatenate([[ends[0]], m, [ends[1]]])
        d, keep = np.unique(d, return_index=True)
        routes.parts[name][k] = Part(p.xy, d / p.length, v[keep])
    return routes.frame(), sum(map(len, found.values())), far


def events(gdf, field, table, tfield, start, end=None, offset=None):
    """Olay tablosunu haritaya çizer: end yoksa nokta, varsa çizgi. Yerleşmeyenler 'konum' alanında açıklanır."""
    routes = Routes(gdf, field)
    a = numbers(table, start, "Ölçü")
    b = numbers(table, end, "Bitiş") if end else None
    off = np.nan_to_num(numbers(table, offset, "Kaydırma")) if offset else np.zeros(len(table))
    geo, state = [], []
    for i, name in enumerate(map(key_of, table[tfield])):
        g, why = None, "Tamam"
        parts = routes.parts.get(name)
        if parts is None:
            why = "Yol bulunamadı"
        elif not np.isfinite(a[i]) or b is not None and not np.isfinite(b[i]):
            why = "Ölçü boş"
        elif b is None:
            for p in parts:
                d = p.at(a[i])
                if d is not None:
                    g = shapely.Point(p.place(d, off[i])[0])
                    break
            else:
                why = "Ölçü yolun dışında"
        else:
            lo, hi = sorted((a[i], b[i]))
            cut = [(p, s, e) for p in parts for s, e in p.pieces(lo, hi)]
            if cut:
                g = _line([q for c in cut for q in shapely.get_parts(c[0].cut(c[1], c[2], off[i]))])
                low, high = min(p.m.min() for p in parts), max(p.m.max() for p in parts)
                if lo < low - EPS * max(1, abs(low)) or hi > high + EPS * max(1, abs(high)):
                    why = "Bir bölümü yolun dışında"
            else:
                why = "Uzunluğu sıfır" if hi - lo <= EPS else "Ölçü yolun dışında"
        geo.append(g)
        state.append(why)
    rows = pd.DataFrame(table.drop(columns=table.geometry.name) if isinstance(table, gpd.GeoDataFrame) and table._geometry_column_name in table.columns else table).reset_index(drop=True)
    return routes.out(rows.assign(konum=state), geo), pd.Series(state)


def locate(gdf, field, features, reach=50.0):
    """Nesnelerin yol üzerindeki ölçüsü. Nokta: ölçü ve uzaklık; çizgi ve alan: başlangıç ve bitiş ölçüsü."""
    routes = Routes(gdf, field)
    rows = features.reset_index(drop=True)
    geo = shapely.force_2d(rows.geometry.to_crs(routes.work).to_numpy())
    good = np.array([g is not None and not g.is_empty for g in geo], bool)
    if not good.any():
        raise PaftaError("Katmanda geometrisi olan nesne yok.")
    data = pd.DataFrame(rows.drop(columns=rows.geometry.name))
    if np.isin(shapely.get_type_id(geo[good]), (0,)).all():
        idx = np.nonzero(good)[0]
        out, pts, src = [], [], []
        for i, (name, p, d, off) in zip(idx, routes.near(geo[good])):
            if off > reach:
                continue
            at, way = p.place(d)
            v = shapely.get_coordinates(geo[i])[0] - at
            side = way[1] * v[0] - way[0] * v[1]
            out.append((name, p.measure(d), off if side >= 0 else -off))
            pts.append(geo[i])
            src.append(i)
        frame = data.iloc[src].reset_index(drop=True)
        for k, c in enumerate(("yol", "ölçü", "kaydırma")):
            frame[_free(frame, c)] = [r[k] for r in out]
        return routes.out(frame, pts), int(len(rows) - len(out))
    flat = [(n, p, shapely.linestrings(p.xy)) for n, ps in routes.parts.items() for p in ps]
    tree = shapely.STRtree([l for *_, l in flat])
    areas = np.array([g if g is None or g.geom_type.endswith("Polygon") else shapely.buffer(g, reach) for g in geo], dtype=object)
    out, lines, src = [], [], []
    for i, k in zip(*tree.query(areas, predicate="intersects")):
        name, p, line = flat[k]
        for piece in shapely.get_parts(shapely.line_merge(shapely.intersection(line, areas[i]))):
            if piece.geom_type != "LineString" or piece.length <= EPS:
                continue
            s, e = sorted(shapely.line_locate_point(line, shapely.get_point(piece, [0, -1])))
            m = sorted((p.measure(s), p.measure(e)))
            out.append((name, *m))
            lines.append(p.cut(s, e))
            src.append(i)
    frame = data.iloc[src].reset_index(drop=True)
    for k, c in enumerate(("yol", "baş_ölçü", "son_ölçü")):
        frame[_free(frame, c)] = [r[k] for r in out]
    return routes.out(frame, lines), int(len(rows) - len(set(src)))


def _free(frame, name):
    n, k = name, 2
    while n in frame.columns:
        n, k = f"{name}_{k}", k + 1
    return n


def stations(gdf, field, step=1000.0, tick=0.0, pattern="km"):
    """Yol boyunca eşit ölçü aralığında işaretler: noktalar (etiketli) ve istenirse yola dik çentikler."""
    if step <= 0:
        raise PaftaError("Aralık sıfırdan büyük olmalı.")
    routes = Routes(gdf, field)
    rows, pts, ticks = [], [], []
    for name, parts in routes.parts.items():
        seen = set()
        for p in parts:
            first, last = np.ceil(p.m.min() / step - 1e-9), np.floor(p.m.max() / step + 1e-9)
            if last - first > 1_000_000:
                raise PaftaError("Aralık çok küçük; bir milyondan fazla işaret çıkıyor.")
            for k in range(int(first), int(last) + 1):
                d = p.at(k * step)
                if d is None or k in seen:
                    continue
                seen.add(k)
                at, way = p.place(d)
                m = k * step
                text = f"{int(m // 1000)}+{m % 1000:03.0f}" if pattern == "km" and m >= 0 else f"{m:g}"
                rows.append((name, m, text, float(np.degrees(np.arctan2(way[0], way[1])) % 360)))
                pts.append(shapely.Point(at))
                if tick > 0:
                    n = np.array([way[1], -way[0]]) * tick / 2
                    ticks.append(shapely.linestrings([at - n, at + n]))
    data = pd.DataFrame(rows, columns=["yol", "ölçü", "etiket", "yön"])
    return routes.out(data, pts), routes.out(data.copy(), ticks) if ticks else None


def overlay(a, fa, b, fb, how="inner"):
    """İki çizgi olay tablosunu ölçüye göre kesiştirir ya da birleştirir. fa, fb: (yol, başlangıç, bitiş) alanları."""
    sides = []
    for t, (r, s, e) in ((a, fa), (b, fb)):
        t = pd.DataFrame(t.drop(columns=t.geometry.name) if isinstance(t, gpd.GeoDataFrame) and t._geometry_column_name in t.columns else t).reset_index(drop=True)
        lo, hi = numbers(t, s, "Başlangıç"), numbers(t, e, "Bitiş")
        sides.append((t.drop(columns=[r, s, e]), np.array([key_of(v) for v in t[r]], dtype=object), np.fmin(lo, hi), np.fmax(lo, hi)))
    (ta, ra, a0, a1), (tb, rb, b0, b1) = sides
    out = []
    by = [pd.Series(range(len(r))).groupby(r).indices for r in (ra, rb)]
    for name in dict.fromkeys([n for n in (*ra, *rb) if n is not None]):
        ia, ib = (g.get(name, np.empty(0, int)) for g in by)
        if how == "inner":
            i, j = np.nonzero((np.minimum(a1[ia][:, None], b1[ib][None]) - np.maximum(a0[ia][:, None], b0[ib][None])) > EPS)
            out += [(name, max(a0[ia[x]], b0[ib[y]]), min(a1[ia[x]], b1[ib[y]]), ia[x], ib[y]) for x, y in zip(i, j)]
            continue
        cuts = np.unique(np.concatenate([a0[ia], a1[ia], b0[ib], b1[ib]]))
        cuts = cuts[np.isfinite(cuts)]
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e - s <= EPS:
                continue
            mid = (s + e) / 2
            left, right = ia[(a0[ia] < mid) & (a1[ia] > mid)], ib[(b0[ib] < mid) & (b1[ib] > mid)]
            if len(left) or len(right):
                out += [(name, s, e, x, y) for x in (left if len(left) else [-1]) for y in (right if len(right) else [-1])]
    if not out:
        raise PaftaError("İki tabloda aynı yolda çakışan aralık yok.")
    name, s, e, x, y = zip(*out)
    frame = pd.DataFrame({"yol": name, "baş_ölçü": s, "son_ölçü": e})
    for t, take in ((ta, x), (tb, y)):
        part = t.reindex([k if k >= 0 else None for k in take]).reset_index(drop=True)
        for c in part.columns:
            frame[_free(frame, str(c))] = part[c]
    return _merge(frame)


def _merge(frame):
    """Aynı bilgileri taşıyan bitişik aralıkları birleştirir."""
    return dissolve(frame, ("yol", "baş_ölçü", "son_ölçü"), [c for c in frame.columns if c not in ("yol", "baş_ölçü", "son_ölçü")], touch_only=True)


def dissolve(table, fields, by, touch_only=False):
    r, s, e = fields
    t = pd.DataFrame(table)
    lo, hi = numbers(t, s, "Başlangıç"), numbers(t, e, "Bitiş")
    code = t[[r, *by]].astype(object).where(t[[r, *by]].notna(), None).apply(lambda row: tuple(map(str, row)), axis=1)
    code = pd.factorize(code)[0]
    order = np.lexsort((np.fmin(lo, hi), code))
    keep, a, b = [], [], []
    for i in order:
        x, y = min(lo[i], hi[i]), max(lo[i], hi[i])
        if not np.isfinite([x, y]).all():
            continue
        if keep and code[keep[-1]] == code[i] and (abs(x - b[-1]) <= EPS if touch_only else x <= b[-1] + EPS):
            b[-1] = max(b[-1], y)
        else:
            keep.append(i)
            a.append(x)
            b.append(y)
    out = t.iloc[keep][[r, *by]].reset_index(drop=True)
    out.insert(1, s, a)
    out.insert(2, e, b)
    return out.sort_values([r, s], key=lambda c: c.map(str) if c.name == r else c, kind="stable").reset_index(drop=True)


def from_source(path, sublayer, field):
    """Dosyadaki M değerlerini (ArcGIS yolları) okuyup ölçü tablosuna çevirir."""
    info = pyogrio.read_info(path, layer=sublayer)
    name = sublayer or info.get("layer_name")
    column = info.get("geometry_name") or "geometry"
    try:
        q = '"' + str(column).replace('"', '""') + '"'
        t = pyogrio.read_dataframe(path, sql=f'SELECT "{str(field).replace(chr(34), chr(34) * 2)}" AS yol, ST_AsText({q}) AS w FROM "{str(name).replace(chr(34), chr(34) * 2)}"',
                                   sql_dialect="SQLITE", read_geometry=False)
    except Exception as exc:
        raise PaftaError(f"Dosyadaki ölçüler okunamadı: {exc}") from exc
    geo = shapely.from_wkt(t["w"].to_numpy(dtype=object), on_invalid="ignore")
    if not shapely.has_m(geo).any():
        raise PaftaError("Bu katmanda M değeri yok. Ölçüleri “Yol oluştur” ile üret.")
    crs = info["crs"]
    if not crs:
        raise PaftaError("Katmanın koordinat sistemi tanımlı olmalı.")
    routes = Routes.__new__(Routes)
    routes.crs, routes.work, routes.fields, routes.parts = crs, work_crs(gpd.GeoDataFrame(geometry=gpd.GeoSeries(shapely.force_2d(geo), crs=crs))), str(field), {}
    from pyproj import Transformer
    move = Transformer.from_crs(crs, routes.work, always_xy=True)
    skipped = 0
    for key, g in zip(map(key_of, t["yol"]), geo):
        for p in shapely.get_parts(g) if g is not None else ():
            c = shapely.get_coordinates(p, include_m=True)
            ok = np.isfinite(c[:, 2])
            xy = np.column_stack(move.transform(c[:, 0], c[:, 1]))
            d = _along(xy)
            if key is None or ok.sum() < 2 or d[-1] == 0:
                skipped += 1
                continue
            routes.parts.setdefault(key, []).append(Part(xy, measures=np.interp(d, d[ok], c[ok, 2])))
    if not routes.parts:
        raise PaftaError("Ölçüsü dolu yol bulunamadı.")
    return routes.frame(), skipped
