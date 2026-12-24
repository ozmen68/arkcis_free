"""Havacılık: pist engel sınırlama yüzeyleri (ICAO Ek 14, Cilt I, Bölüm 4) ve engel denetimi.

Tablo, 2030'da uygulanacak yeni yüzeylerden (OFS/OES) önceki yürürlükteki ölçülerdir. Resmî iş için
sonuç, ulusal otoritenin güncel yayınıyla karşılaştırılmalıdır.
"""
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .core import PaftaError
from .network import work_crs


@dataclass
class Rule:
    cone: float             # konik yüzeyin iç yatay üstündeki yüksekliği
    radius: float           # iç yatay yarıçapı
    edge: float             # yaklaşma iç kenarı
    gap: float              # pist başından uzaklık
    spread: float           # yanlara açılma
    parts: tuple            # yaklaşma bölümleri: (uzunluk, eğim)
    side: float             # geçiş yüzeyi eğimi
    climb: tuple            # kalkış: iç kenar, uzaklık, açılma, son genişlik, uzunluk, eğim


HEIGHT, CONE = 45.0, .05
CLIMB = {1: (60, 30, .10, 380, 1600, .05), 2: (80, 60, .10, 580, 2500, .04), 3: (180, 60, .125, 1200, 15000, .02), 4: (180, 60, .125, 1200, 15000, .02)}
LONG = ((3000, .02), (3600, .025), (8400, 0.0))
RULES = {
    "Aletsiz": {1: (35, 2000, 60, 30, .10, ((1600, .05),), .2), 2: (55, 2500, 80, 60, .10, ((2500, .04),), .2),
                3: (75, 4000, 150, 60, .10, ((3000, .0333),), .143), 4: (100, 4000, 150, 60, .10, ((3000, .025),), .143)},
    "Hassas olmayan yaklaşma": {1: (60, 3500, 140, 60, .15, ((2500, .0333),), .2), 2: (60, 3500, 140, 60, .15, ((2500, .0333),), .2),
                                3: (75, 4000, 280, 60, .15, LONG, .143), 4: (100, 4000, 280, 60, .15, LONG, .143)},
    "Hassas yaklaşma": {1: (60, 3500, 140, 60, .15, ((3000, .025), (12000, .03)), .143), 2: (60, 3500, 140, 60, .15, ((3000, .025), (12000, .03)), .143),
                        3: (100, 4000, 280, 60, .15, LONG, .143), 4: (100, 4000, 280, 60, .15, LONG, .143)},
}


def rule(kind, code):
    if code not in (1, 2, 3, 4):
        raise PaftaError("Pist kod numarası 1, 2, 3 ya da 4 olmalı.")
    return Rule(*RULES[kind][code], CLIMB[code])


class Runway:
    def __init__(self, gdf, z0, z1, kind, code, datum=None):
        if len(gdf) != 1 or gdf.geometry.iloc[0] is None:
            raise PaftaError("Pist eksenini tek bir çizgi olarak ver; katmanda birden çok çizgi varsa birini seç.")
        self.crs, self.work = gdf.crs, work_crs(gdf)
        c = shapely.get_coordinates(gdf.geometry.to_crs(self.work).iloc[0])
        self.a, self.b = c[0], c[-1]
        self.length = float(np.hypot(*(self.b - self.a)))
        if self.length < 100:
            raise PaftaError("Pist ekseni 100 m'den kısa.")
        self.u = (self.b - self.a) / self.length
        self.n = np.array([-self.u[1], self.u[0]])
        self.z, self.rule = (float(z0), float(z1)), rule(kind, code)
        self.datum = min(self.z) if datum is None else datum

    def local(self, xy):
        d = np.asarray(xy, float) - self.a
        return d @ self.u, d @ self.n

    def world(self, x, y):
        return self.a + np.multiply.outer(x, self.u) + np.multiply.outer(y, self.n)

    def ends(self):
        """(ad, dışa uzaklık işlevi, eşik kotu): iki pist başı için."""
        return ((1, lambda x: -x, self.z[0]), (2, lambda x: x - self.length, self.z[1]))

    def _rise(self, s):
        out, at, h = np.zeros_like(s), 0.0, 0.0
        for size, slope in self.rule.parts:
            out = np.where(s > at, h + (np.clip(s, at, at + size) - at) * slope, out)
            h, at = h + size * slope, at + size
        return out

    def limits(self, xy):
        """Her yüzeyin noktalardaki kotu; yüzeyin dışında NaN. Sütun adları yüzey adlarıdır."""
        r = self.rule
        x, y = self.local(xy)
        top = self.datum + HEIGHT
        out = {}
        far = np.hypot(np.maximum(np.maximum(-r.gap - x, x - self.length - r.gap), 0), y)
        out["İç yatay"] = np.where(far <= r.radius, top, np.nan)
        out["Konik"] = np.where((far > r.radius) & (far <= r.radius + r.cone / CONE), top + (far - r.radius) * CONE, np.nan)
        base = np.interp(x, [0, self.length], self.z)
        inside = (x >= -r.gap) & (x <= self.length + r.gap)
        aside = np.abs(y) - r.edge / 2
        slope = np.where(inside & (aside >= 0), base + aside * r.side, np.nan)
        out["Pist şeridi"] = np.where(inside & (aside < 0), base, np.nan)
        total = sum(p[0] for p in r.parts)
        for k, away, z in self.ends():
            s = away(x) - r.gap
            half = r.edge / 2 + r.spread * s
            on = (s >= 0) & (s <= total)
            h = z + self._rise(s)
            out[f"Yaklaşma {k}"] = np.where(on & (np.abs(y) <= half), h, np.nan)
            slope = np.where(on & (np.abs(y) > half) & (h < top), h + (np.abs(y) - half) * r.side, slope)
            edge, gap, spread, final, length, rise = r.climb
            t = away(x) - gap
            wide = np.minimum(edge / 2 + spread * t, final / 2)
            out[f"Kalkış {k}"] = np.where((t >= 0) & (t <= length) & (np.abs(y) <= wide), z + t * rise, np.nan)
        out["Geçiş"] = np.where(slope <= top, slope, np.nan)
        return pd.DataFrame(out)

    def _add(self, rows, name, x, y, z):
        rows.append((name, float(min(z)), float(max(z)), shapely.polygons(np.column_stack([self.world(np.asarray(x, float), np.asarray(y, float)), z]))))

    def surfaces(self):
        """3B yüzeyler (Z = kot)."""
        r, rows, top = self.rule, [], self.datum + HEIGHT
        L, g, e = self.length, r.gap, r.edge / 2
        self._add(rows, "Pist şeridi", [-g, 0, L, L + g, L + g, L, 0, -g], [-e, -e, -e, -e, e, e, e, e], [self.z[0], self.z[0], self.z[1], self.z[1], self.z[1], self.z[1], self.z[0], self.z[0]])
        axis = shapely.linestrings(self.world(np.array([-g, L + g]), np.zeros(2)))
        inner = shapely.get_coordinates(axis.buffer(r.radius, 32))[:-1]
        outer = shapely.get_coordinates(axis.buffer(r.radius + r.cone / CONE, 32))[:-1]
        flat = np.column_stack([inner, np.full(len(inner), top)])
        rows.append(("İç yatay", top, top, shapely.polygons(flat)))
        high = np.column_stack([outer, np.full(len(outer), top + r.cone)])
        near = shapely.get_coordinates(shapely.get_point(axis, 0))[0]
        if len(inner) == len(outer) and np.hypot(*(inner[0] - near)) < np.hypot(*(outer[0] - near)):
            ring = [shapely.polygons([flat[i], flat[(i + 1) % len(flat)], high[(i + 1) % len(high)], high[i]]) for i in range(len(flat))]
            rows.append(("Konik", top, top + r.cone, shapely.multipolygons(ring)))
        for k, away, z in self.ends():
            sign = -1 if k == 1 else 1
            place = lambda s: -g - s if sign < 0 else L + g + s
            at, h, sides = 0.0, z, []
            for size, slope in r.parts:
                a, b = at, at + size
                w0, w1, h1 = e + r.spread * a, e + r.spread * b, h + size * slope
                self._add(rows, f"Yaklaşma {k}", [place(a), place(b), place(b), place(a)], [-w0, -w1, w1, w0], [h, h1, h1, h])
                if h < top:
                    stop = min(b, a + (top - h) / slope) if slope else b
                    sides.append((a, stop, w0, e + r.spread * stop, h, h + (stop - a) * slope))
                at, h = b, h1
            for a, b, w0, w1, h0, h1 in sides:
                for m in (-1, 1):
                    self._add(rows, "Geçiş", [place(a), place(b), place(b), place(a)], [m * w0, m * w1, m * (w1 + (top - h1) / r.side), m * (w0 + (top - h0) / r.side)], [h0, h1, top, top])
            edge, gap, spread, final, length, rise = r.climb
            turn = min(length, (final - edge) / 2 / spread)
            place = lambda s: -gap - s if sign < 0 else L + gap + s
            stops = [0, turn, length] if turn < length else [0, length]
            half = [edge / 2 + spread * min(s, turn) for s in stops]
            self._add(rows, f"Kalkış {k}", [place(s) for s in stops] + [place(s) for s in reversed(stops)], [-w for w in half] + half[::-1], [z + s * rise for s in stops + stops[::-1]])
        for m in (-1, 1):
            up = [e + (top - z) / r.side for z in self.z]
            self._add(rows, "Geçiş", [-g, 0, L, L + g, L + g, L, 0, -g], [m * v for v in (e, e, e, e, up[1], up[1], up[0], up[0])],
                      [self.z[0], self.z[0], self.z[1], self.z[1], top, top, top, top])
        rows.sort(key=lambda r: -shapely.area(shapely.envelope(r[3])) if not r[0].startswith(("Yaklaşma", "Pist")) else 0)     # büyükler altta
        return gpd.GeoDataFrame([r[:3] for r in rows], columns=["yüzey", "alt_kot", "üst_kot"], geometry=gpd.GeoSeries([r[3] for r in rows], crs=self.work)).to_crs(self.crs)


def check(runway, obstacles, top):
    """Engellerin tepe kotunu yüzeylerle karşılaştırır. top: tepe kotu dizisi."""
    geo = obstacles.geometry.to_crs(runway.work)
    empty = geo.isna() | geo.is_empty
    top = np.asarray(top, float)
    good = ~empty.to_numpy() & np.isfinite(top)
    if not good.any():
        raise PaftaError("Geometrisi ve kotu olan engel yok.")
    # Alan ve çizgilerde bütün köşeler denetlenir, en kısıtlayıcı olan yazılır.
    xy, owner = shapely.get_coordinates(shapely.segmentize(geo[good].to_numpy(), 25.0), return_index=True)
    lim = runway.limits(xy)
    low = lim.min(axis=1).to_numpy()
    name = lim.fillna(np.inf).idxmin(axis=1).where(lim.notna().any(axis=1), "Yüzeylerin dışında").to_numpy()
    first = pd.Series(np.where(np.isfinite(low), low, np.inf)).groupby(owner).idxmin().to_numpy()
    out = obstacles[good].reset_index(drop=True).copy()
    out["tepe_kotu"], out["izin_kotu"], out["yüzey"] = top[good], low[first], name[first]
    out["aşma_m"] = (out["tepe_kotu"] - out["izin_kotu"]).round(3)
    out["durum"] = np.where(out["izin_kotu"].isna(), "Dışında", np.where(out["aşma_m"] > 0, "Engel", "Uygun"))
    return out, int((~good).sum())
