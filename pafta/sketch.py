"""Ölçülendirme, röper ölçüleri ve kroki sayfası."""
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import layout as lay
from . import render, survey
from .core import Layer, PaftaError

SCALES = (50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)
SIDES = {"Dışarı": 1, "İçeri": -1, "Üzerinde": 0}


def _tr(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def dimensions(layer, away=1.5, side=1, digits=2, least=0.0):
    """Her kenar için ölçü çizgisi. İki parselin ortak kenarı bir kez ölçülür ve kendi üzerinde yazılır."""
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if not len(g) or (shapely.get_dimensions(g.geometry.values) == 0).any():
        raise PaftaError("Ölçülendirmek için çizgi ya da alan katmanı seç.")
    survey._metric(g, layer.name)
    edges = {}
    for geom in g.geometry:
        for part in shapely.get_parts(geom):
            rings = [part.exterior, *part.interiors] if part.geom_type == "Polygon" else [part]
            for n, ring in enumerate(rings):
                c = shapely.get_coordinates(ring)
                flip = part.geom_type == "Polygon" and shapely.is_ccw(ring) != (n == 0)
                c = c[::-1] if flip else c
                for a, b in zip(c, c[1:]):
                    if np.hypot(*(b - a)) < max(least, 1e-6):
                        continue
                    key = tuple(sorted((tuple(np.round(a, 3)), tuple(np.round(b, 3)))))
                    edges.setdefault(key, []).append((a, b))       # alanın içi solda kalır
    rows, lines = [], []
    for used in edges.values():
        a, b = used[0]
        d = (b - a) / np.hypot(*(b - a))
        shift = np.array([d[1], -d[0]]) * (away * side if len(used) == 1 else 0)
        lines.append(shapely.LineString([a + shift, b + shift]))
        length = float(np.hypot(*(b - a)))
        rows.append((_tr(length, digits), length, round(float(survey.bearing(*(b - a))), 4)))
    out = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["ölçü", "uzunluk", "semt_grad"]), geometry=lines, crs=g.crs)
    out["ölçü"] = out["ölçü"].astype("string")
    return out


def ties(points, field, refs, count=3, reach=50.0):
    """Röper ölçüleri: her noktadan, çevreye en iyi dağılan sabit köşelere uzaklık. (ölçü çizgileri, röper noktaları)"""
    names, _ = survey._named(points, field) if field else (None, None)
    p = points.subset()
    p = p[p.geometry.notna() & ~p.geometry.is_empty]
    if not len(p) or not (p.geom_type == "Point").all():
        raise PaftaError("Röperlenecek noktalar nokta katmanı olmalı.")
    survey._metric(p, points.name)
    names = list(names) if names else [str(i + 1) for i in range(len(p))]
    r = refs.subset()
    r = r[r.geometry.notna() & ~r.geometry.is_empty].to_crs(p.crs)
    if not len(r):
        raise PaftaError(f"{refs.name} katmanında sabit nesne yok.")
    c = np.unique(np.round(shapely.get_coordinates(r.geometry.values), 3), axis=0)
    rows, lines, used, short = [], [], {}, []
    for name, q in zip(names, np.column_stack([p.geometry.x, p.geometry.y])):
        d = c - q
        far = np.hypot(*d.T)
        near = np.flatnonzero((far <= reach) & (far > .05))
        near = near[np.argsort(far[near])][:200]
        ang, picked = np.arctan2(d[near, 0], d[near, 1]), []
        while len(picked) < min(count, len(near)):
            if not picked:
                score = -far[near]
            else:                                                  # açıca uzak, mesafece yakın olan
                apart = np.min([np.abs((ang - ang[k] + np.pi) % (2 * np.pi) - np.pi) for k in picked], axis=0)
                score = np.minimum(apart, 2 * np.pi / count) / (2 * np.pi / count) - far[near] / reach * .5
                score[picked] = -np.inf
            picked.append(int(np.argmax(score)))
        if len(picked) < count:
            short.append(name)
        for k in picked:
            i = near[k]
            ref = used.setdefault(i, f"R{len(used) + 1}")
            rows.append((name, ref, _tr(far[i]), round(float(far[i]), 3), round(float(survey.bearing(*d[i])), 4)))
            lines.append(shapely.LineString([q, c[i]]))
    if not rows:
        raise PaftaError(f"Noktaların {reach:g} m çevresinde sabit nesne köşesi yok.")
    out = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["nokta", "röper", "ölçü", "uzunluk", "semt_grad"]).astype({"nokta": "string", "röper": "string", "ölçü": "string"}), geometry=lines, crs=p.crs)
    at = np.array(list(used))
    marks = gpd.GeoDataFrame({"röper": pd.array(list(used.values()), dtype="string"), "Y": c[at, 0], "X": c[at, 1]}, geometry=shapely.points(c[at]), crs=p.crs)
    return out, marks, short


def dimension_layer(name, gdf):
    out = Layer(name, gdf)
    out.color, out.width, out.label_field, out.label_along, out.label_size = "#b3261e", .7, "ölçü", True, 11
    return out


def mark_layer(name, gdf, field, color="#1c2430", marker="daire", size=6.0):
    out = Layer(name, gdf)
    out.color, out.label_field, out.marker, out.size, out.label_size = color, field, marker, size, 11
    return out


def draw(layer, name=None, kind="aplikasyon", refs=None, count=3, reach=50.0, away=1.5):
    """Krokinin katmanları: [parsel, köşe noktaları, (röperler), ölçüler]"""
    points, table = survey.corners(layer, name)
    if len(points) > 60:
        raise PaftaError(f"{len(points)} köşe tek krokiye sığmaz. Krokisi çizilecek parselleri seç.")
    g = layer.subset()
    own = Layer("Kroki: parsel", g[g.geometry.notna()].reset_index(drop=True))
    own.color, own.width, own.pattern = "#1c2430", 2.0, "boş"
    corners = mark_layer("Kroki: köşeler", points, "nokta", "#1c2430")
    if kind != "röper":
        return [corners, dimension_layer("Kroki: ölçüler", dimensions(layer, away)), own]
    if refs is None:
        raise PaftaError("Röperli kroki için bina, direk ya da duvar gibi sabit nesnelerin katmanını seç.")
    lines, marks, _ = ties(corners, "nokta", refs, count, reach)
    return [corners, mark_layer("Kroki: röperler", marks, "röper", "#0b5cad", "üçgen"), dimension_layer("Kroki: ölçüler", lines), own]


def sheet(layers, layer, name, kind, place, title, map_name, hidden=()):
    """draw() katmanlarından sayfa düzeni."""
    g = layers[-1].gdf
    label = ", ".join(render.format_value(v) for v in g[name]) if name else str(len(g))
    b = np.array([l.gdf.total_bounds for l in layers])
    ext = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
    where = [p.strip() for p in place.split(",")] + [""] * 3
    info = [("İl", where[0]), ("İlçe", where[1]), ("Mahalle", where[2]), ("Parsel", label), ("Alan", f"{_tr(g.area.sum())} m²"), ("Köşe sayısı", str(len(layers[0].gdf)))]
    ties_ = kind == "röper"
    table, fields = (layers[2], ["nokta", "röper", "ölçü", "semt_grad"]) if ties_ else (layers[0], ["nokta", "Y", "X"])
    return page(title or ("Röperli kroki" if ties_ else "Aplikasyon krokisi"), map_name, ext, info, table.name, fields, len(table.gdf), hidden)


def nice_scale(width, height, w, h):
    """Alanın (m) w x h mm'lik çerçeveye sığdığı en büyük yuvarlak ölçek paydası."""
    need = max(width / w, height / h) * 1000 * 1.15
    return next((s for s in SCALES if s >= need), int(math.ceil(need / 5000) * 5000))


def page(title, map_name, extent, info, table, fields, rows, hidden=(), scale=None):
    """A4 dikey kroki: başlık, bilgi kutusu, harita, çizelge, imza yerleri. `info`: [(ad, değer)]"""
    W, H, m = 210, 297, 10
    size = 2.8 if rows <= 14 else 2.8 * 14 / min(rows, 26)
    tall = min(rows + 1, 27) * size * 1.9
    box = 4.7 * math.ceil(len(info) / 2) + 3
    top = m + 12 + box + 3
    foot = 26
    mh = H - top - tall - foot - m - 8
    cx, cy = (extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2
    scale = scale or nice_scale(extent[2] - extent[0], extent[3] - extent[1], W - 2 * m, mh)
    layout = {"name": title, "page": "A4", "portrait": True, "items": [], "series": None}
    add = layout["items"].append
    add(lay.item("text", m, m, W - 2 * m, 9, text=title.replace("i", "İ").upper(), size=6, bold=True, align="orta"))
    add(lay.item("box", m, m + 12, W - 2 * m, box))
    half = math.ceil(len(info) / 2)
    for k, part in enumerate((info[:half], info[half:])):
        add(lay.item("text", m + 3 + k * 95, m + 13.5, 90, box - 2, text="\n".join(f"{a}: {b}" for a, b in part), size=3.2))
    r = scale / 2000
    add(lay.item("map", m, top, W - 2 * m, mh, extent=[cx - r * (W - 2 * m), cy - r * mh, cx + r * (W - 2 * m), cy + r * mh], scale=scale, hidden=list(hidden), source=map_name))
    add(lay.item("north", W - m - 17, top + 3, 13, 17))
    y = top + mh + 4
    if rows:
        add(lay.item("table", m, y, W - 2 * m, tall, layer=table, fields=list(fields), size=size, digits={"Y": 3, "X": 3, "semt_grad": 4}))
        y += tall + 3
    add(lay.item("scalebar", m, H - m - 18, 60, 9))
    add(lay.item("text", m, H - m - 8, 85, 8, text="Ölçek {ölçek}\n{koordinat}", size=2.6))
    add(lay.item("text", 98, H - m - 18, 50, 18, text="Düzenleyen\n\nİmza:", size=3))
    add(lay.item("text", 152, H - m - 18, 48, 18, text="Tarih: {tarih}", size=3))
    return layout
