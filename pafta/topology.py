"""Topoloji kuralları: denetim, hata katmanı ve otomatik düzeltme."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .core import PaftaError

# anahtar: (başlık, geometri boyutları, diğer katman gerekir mi)
RULES = {
    "valid": ("Geometri geçerli olmalı", (0, 1, 2), False),
    "duplicate": ("Aynı geometri iki kez bulunmamalı", (0, 1, 2), False),
    "overlap": ("Alanlar örtüşmemeli", (2,), False),
    "gap": ("Alanlar arasında boşluk olmamalı", (2,), False),
    "covered": ("Alanlar diğer katmanın alanlarıyla tümüyle örtülmeli", (2,), True),
    "not_over": ("Alanlar diğer katmanın alanlarıyla örtüşmemeli", (2,), True),
    "inside": ("Noktalar diğer katmanın alanları içinde olmalı", (0,), True),
    "on_line": ("Noktalar diğer katmanın çizgileri üzerinde olmalı", (0,), True),
    "dangle": ("Çizgi uçları boşta kalmamalı", (1,), False),
    "crossing": ("Çizgiler düğüm olmadan kesişmemeli", (1,), False),
    "line_overlap": ("Çizgiler üst üste binmemeli", (1,), False),
    "self_cross": ("Çizgi kendini kesmemeli", (1,), False),
}
FIXABLE = ("valid", "duplicate", "overlap", "gap")


def rules_for(layer):
    dims = {int(d) for d in shapely.get_dimensions(layer.gdf.geometry.dropna().to_numpy(object)) if d >= 0}
    return {k: v for k, v in RULES.items() if dims & set(v[1])}


def default_tolerance(crs):
    return 1e-8 if crs is not None and crs.is_geographic else 1e-3


def _wide(geoms, tol):
    """Hesap yuvarlamasından doğan, `tol` değerinden ince şeritleri eler."""
    length = shapely.length(geoms)
    return shapely.area(geoms) * 2 > np.maximum(length, 1e-300) * tol


def _parts(geoms, dim):
    parts, owner = shapely.get_parts(geoms, return_index=True)
    while (shapely.get_type_id(parts) > 3).any():
        parts, again = shapely.get_parts(parts, return_index=True)
        owner = owner[again]
    ok = shapely.get_dimensions(parts) == dim
    return parts[ok], owner[ok]


def _pairs(geoms, predicate="intersects"):
    left, right = shapely.STRtree(geoms).query(geoms, predicate=predicate)
    once = left < right
    return left[once], right[once]


def check(layer, rules, other=None, tol=None):
    """Hataları döndürür: kural, kayıt (ve ikinci kayıt) sıra numarası, büyüklük, geometri."""
    if not rules:
        raise PaftaError("En az bir kural seç.")
    a = layer.gdf.geometry
    tol = default_tolerance(a.crs) if tol is None else tol
    found = []

    def add(rule, first, second, geoms):
        for i, j, g in zip(first, second, geoms):
            found.append((rule, int(i) + 1, None if j is None else int(j) + 1, g))

    raw = a.to_numpy(object)
    use = np.flatnonzero(~shapely.is_missing(raw) & ~shapely.is_empty(raw))
    raw = raw[use]
    invalid = ~shapely.is_valid(raw)
    if "valid" in rules:
        bad = np.flatnonzero(invalid)
        add("valid", use[bad], [None] * len(bad), raw[bad])
    good = raw.copy()
    good[invalid] = shapely.make_valid(raw[invalid])
    dims = shapely.get_dimensions(good)
    second = None
    if any(RULES[r][2] for r in rules):
        if other is None:
            raise PaftaError("Seçilen kurallardan biri için ikinci bir katman gerekir.")
        b = other.gdf.geometry
        if (a.crs is None) != (b.crs is None):
            raise PaftaError("Katmanlardan birinin koordinat sistemi tanımsız. Önce onu tanımla.")
        b = b.to_crs(a.crs) if a.crs is not None else b
        second = b[b.notna() & ~b.is_empty].make_valid().to_numpy(object)

    if "duplicate" in rules:
        seen = {}
        for i, key in zip(use, shapely.to_wkb(shapely.normalize(good))):
            if key in seen:
                add("duplicate", [i], [seen[key]], [a.iloc[i]])
            else:
                seen[key] = i
    poly = np.flatnonzero(dims == 2)
    if "overlap" in rules and len(poly):
        l, r = _pairs(good[poly])
        cut, owner = _parts(shapely.intersection(good[poly[l]], good[poly[r]]), 2)
        keep = _wide(cut, tol)
        add("overlap", use[poly[l]][owner][keep], use[poly[r]][owner][keep], cut[keep])
    if "gap" in rules and len(poly):
        whole = shapely.union_all(good[poly])
        holes = [shapely.Polygon(ring) for g in shapely.get_parts(whole) for ring in getattr(g, "interiors", ())]
        holes = np.array([h for h in holes if _wide(h, tol)], object)
        if len(holes):
            tree = shapely.STRtree(good[poly])
            near = [tree.query(h, predicate="intersects") for h in holes]
            # tek alanın kendi iç boşluğu (ör. avlu) hata değildir
            some = [k for k, n in enumerate(near) if len(n) > 1]
            add("gap", [use[poly[near[k][0]]] for k in some], [use[poly[near[k][1]]] for k in some], holes[some])
    for key, inside in (("covered", True), ("not_over", False)):
        if key in rules and len(poly):
            cover = second[shapely.get_dimensions(second) == 2]
            tree = shapely.STRtree(cover)
            for i in poly:
                hit = cover[tree.query(good[i], predicate="intersects")]
                mask = shapely.union_all(hit) if len(hit) else shapely.Polygon()
                rest = shapely.difference(good[i], mask) if inside else shapely.intersection(good[i], mask)
                cut, _ = _parts(np.array([rest], object), 2)
                cut = cut[_wide(cut, tol)]
                add(key, [use[i]] * len(cut), [None] * len(cut), cut)
    points = np.flatnonzero(dims == 0)
    if "inside" in rules and len(points):
        area = second[shapely.get_dimensions(second) == 2]
        ok = np.zeros(len(points), bool)
        ok[shapely.STRtree(area).query(good[points], predicate="intersects")[0]] = True
        add("inside", use[points[~ok]], [None] * int((~ok).sum()), good[points[~ok]])
    if "on_line" in rules and len(points):
        line = second[shapely.get_dimensions(second) == 1]
        ok = np.zeros(len(points), bool)
        if len(line):
            ok[shapely.STRtree(line).query(good[points], predicate="dwithin", distance=tol)[0]] = True
        add("on_line", use[points[~ok]], [None] * int((~ok).sum()), good[points[~ok]])
    lines = np.flatnonzero(dims == 1)
    if len(lines) and {"dangle", "crossing", "line_overlap", "self_cross"} & set(rules):
        parts, owner = _parts(good[lines], 1)
        owner = use[lines[owner]]
        if "self_cross" in rules:
            bad = np.flatnonzero(~shapely.is_simple(parts))
            for k in bad:
                nodes = shapely.get_parts(shapely.node(parts[k]))
                ends = shapely.get_coordinates(shapely.get_point(nodes, 0)).tolist() \
                    + shapely.get_coordinates(shapely.get_point(nodes, -1)).tolist()
                many = {tuple(e) for e in ends if ends.count(e) > 2} or {tuple(ends[0])}
                add("self_cross", [owner[k]], [None], [shapely.multipoints(sorted(many))])
        if "dangle" in rules:
            open_ = np.flatnonzero(~shapely.is_closed(parts))
            ends = np.r_[shapely.get_point(parts[open_], 0), shapely.get_point(parts[open_], -1)]
            mine = np.r_[open_, open_]
            if len(ends):
                e, p = shapely.STRtree(parts).query(ends, predicate="dwithin", distance=tol)
                free = np.ones(len(ends), bool)
                free[e[p != mine[e]]] = False
                # ucun kendi çizgisine değmesi de bağlantıdır
                own = shapely.distance(ends, np.r_[shapely.get_point(parts[open_], -1), shapely.get_point(parts[open_], 0)])
                add("dangle", owner[mine[free & (own > tol)]], [None] * int((free & (own > tol)).sum()), ends[free & (own > tol)])
        if {"crossing", "line_overlap"} & set(rules):
            l, r = _pairs(parts)
            cut = shapely.intersection(parts[l], parts[r])
            if "line_overlap" in rules:
                seg, k = _parts(cut, 1)
                keep = shapely.length(seg) > tol
                add("line_overlap", owner[l][k][keep], owner[r][k][keep], seg[keep])
            if "crossing" in rules:
                pts, k = _parts(cut, 0)
                bounds = shapely.boundary(parts)
                at_end = (shapely.distance(pts, bounds[l][k]) <= tol) & (shapely.distance(pts, bounds[r][k]) <= tol)
                at_end = np.where(np.isnan(shapely.distance(pts, bounds[l][k])), False, at_end)
                add("crossing", owner[l][k][~at_end], owner[r][k][~at_end], pts[~at_end])

    rows = {"kural": [RULES[f[0]][0] for f in found], "kayıt": np.array([f[1] for f in found], "int64"),
            "diğer_kayıt": pd.array([f[2] for f in found], "Int64"),
            "büyüklük": [float(shapely.area(f[3]) or shapely.length(f[3])) for f in found],
            "durum": ["açık"] * len(found)}
    return gpd.GeoDataFrame(rows, geometry=[f[3] for f in found], crs=a.crs)


def fix(layer, errors):
    """Düzeltilebilen hataları giderir. (düzeltilen, atlanan) döndürür; tek adımda geri alınır.

    Örtüşme sonraki kayıttan çıkarılır, boşluk en uzun sınırı paylaşan komşuya eklenir, yinelenen kayıt silinir."""
    names = {RULES[k][0]: k for k in RULES}
    arr = layer.gdf.geometry.to_numpy(dtype=object).copy()
    keep, done = np.ones(len(arr), bool), 0
    order = {"valid": 0, "duplicate": 1, "overlap": 2, "gap": 3}
    rows = sorted(((names.get(r["kural"]), int(r["kayıt"]) - 1, r["diğer_kayıt"], g)
                   for (_, r), g in zip(errors.iterrows(), errors.geometry)), key=lambda t: order.get(t[0], 9))
    for rule, i, j, g in rows:
        if rule not in FIXABLE or i >= len(arr):
            continue
        j = None if pd.isna(j) else int(j) - 1
        if rule == "valid":
            dim = shapely.get_dimensions(arr[i])
            parts, _ = _parts(np.array([shapely.make_valid(arr[i])], object), dim)
            new = shapely.union_all(parts)
            if new.is_empty:
                continue
            arr[i] = new
        elif rule == "duplicate":
            keep[i] = False
        elif rule == "overlap":
            low, high = sorted((i, j))
            cut, _ = _parts(np.array([shapely.difference(shapely.make_valid(arr[high]), g)], object), 2)
            if not len(cut):  # tümüyle içeride kalan alan silinmez, kullanıcı karar verir
                continue
            arr[high] = shapely.union_all(cut)
        else:
            live = np.flatnonzero(keep & ~shapely.is_missing(arr))
            near = live[shapely.STRtree(arr[live]).query(g, predicate="intersects")]
            shared = [shapely.length(shapely.intersection(shapely.boundary(g), shapely.boundary(arr[n]))) for n in near]
            if not len(near) or max(shared) <= 0:
                continue
            n = near[int(np.argmax(shared))]
            arr[n] = shapely.union(arr[n], g)
        done += 1
    if done:
        gdf = layer.gdf.set_geometry(gpd.GeoSeries(arr, index=layer.gdf.index, crs=layer.gdf.crs)
                                     .rename(layer.gdf.geometry.name))
        layer.edit(gdf[keep], source=np.flatnonzero(keep))
    return done, len(rows) - done
