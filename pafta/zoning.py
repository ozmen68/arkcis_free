"""Arazi ve arsa düzenlemesi (3194 sayılı Kanun, 18. madde): düzenleme ortaklık payı, dağıtım ve cetveller.

Hesap, Arazi ve Arsa Düzenlemeleri Hakkında Yönetmelik'in 2025 değişikliğiyle birlikteki hâline göredir: pay en çok %45'tir (md. 14),
oran virgülden sonra yedi basamaktır (md. 4), kapanan yollar ve tescil dışı yerler kamu alanı ihtiyacından düşülür (md. 14),
yer olabildiğince eski yerinden verilir (md. 17), hisse paydası parsel alanıdır (md. 32).
Sonuç bir ön dağıtımdır; tescile esas dosyayı yetkili harita mühendisi hazırlar."""
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.affinity
from scipy import sparse
from scipy.optimize import linprog

from . import survey
from .core import PaftaError

LIMIT = .45
ROWS = {"Kendiliğinden": 0, "Tek sıra": 1, "Sırt sırta iki sıra": 2}


def _areas(layer, what, crs=None):
    g = layer.subset()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    if not len(g) or not g.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise PaftaError(f"{what} alan katmanı olmalı ve boş olmamalı.")
    if crs is not None and g.crs != crs:
        g = g.to_crs(crs)
    survey._metric(g, what)
    if not g.geometry.is_valid.all():
        raise PaftaError(f"{what} içinde geçersiz geometri var. Önce Topoloji ile düzelt.")
    g = g.set_geometry(shapely.force_2d(g.geometry.values))
    a, b = g.sindex.query(g.geometry.values, predicate="intersects")
    a, b = a[a < b], b[a < b]
    if len(a):
        over = shapely.area(shapely.intersection(g.geometry.values[a], g.geometry.values[b]))
        if over.max() > 1:
            i = int(over.argmax())
            raise PaftaError(f"{what} içinde {over[i]:.2f} m² üst üste binen alanlar var ({a[i] + 1}. ve {b[i] + 1}. kayıt). Önce bunu düzelt.")
    return g


def share(parcels, boundary, blocks, name=None, deed=None, tolerance=2.0, before=None, owner=None):
    """Düzenleme ortaklık payı: (parsel çizelgesi, özet satırları, düzenleme alanı, ada tablosu).

    deed: tapu alanı alanı. Bütünü giren parselde fark `tolerance` yüzdesini aşmıyorsa tapu alanı kullanılır.
    before: daha önce kesilmiş oran (%). O parselden yalnızca eksik kalan bölüm kesilir, toplam %45'i geçmez."""
    p = _areas(parcels, "Parseller")
    zone = shapely.union_all(_areas(boundary, "Düzenleme sınırı", p.crs).geometry.values)
    ada = _areas(blocks, "İmar adaları", p.crs)
    out = float(shapely.area(shapely.difference(ada.geometry.values, zone)).sum())
    if out > 1:
        raise PaftaError(f"İmar adalarının {out:,.0f} m²'si düzenleme sınırının dışında.".replace(",", "."))
    inside = shapely.area(shapely.intersection(p.geometry.values, zone))
    keep = inside > .5
    if not keep.any():
        raise PaftaError("Düzenleme sınırının içinde parsel yok.")
    outside = int((~keep).sum())
    p, inside = p[keep].reset_index(drop=True), inside[keep]
    whole = inside >= p.area.to_numpy() - np.maximum(.5, p.area.to_numpy() * 1e-4)
    entering, note = np.round(inside, 2), np.where(whole, "", "kısmen giriyor").astype(object)
    title = np.full(len(p), np.nan)
    if deed:
        title = pd.to_numeric(p[deed], errors="coerce").to_numpy("float64", na_value=np.nan)
        gap = np.abs(title - p.area.to_numpy()) / p.area.to_numpy() * 100
        fine = whole & np.isfinite(title) & (title > 0) & (gap <= tolerance)
        entering = np.where(fine, title, entering)
        note[whole & ~fine] = "tapu alanı uyuşmuyor, hesap alanı kullanıldı"
    total, private = float(entering.sum()), float(ada.area.sum())
    need = zone.area - private
    unregistered = max(0.0, zone.area - float(shapely.area(shapely.intersection(shapely.union_all(p.geometry.values), zone))))
    wanted = total - private                                     # parsellerden kesilmesi gereken alan
    old = np.zeros(len(p))
    if before:
        old = pd.to_numeric(p[before], errors="coerce").fillna(0).to_numpy("float64") / 100
        if (old < 0).any() or (old > LIMIT + 1e-9).any():
            raise PaftaError("Önceki kesinti oranı yüzde olarak 0 ile 45 arasında olmalı.")
    cut_at = lambda rate: np.maximum(0, rate - old) / (1 - old)       # eski yüzölçümüne göre toplam oran `rate` olacak biçimde
    low, high = 0.0, LIMIT
    if wanted <= 0:
        rate = 0.0
    elif (entering * cut_at(LIMIT)).sum() <= wanted:
        rate = LIMIT
    else:
        for _ in range(100):
            rate = (low + high) / 2
            low, high = (rate, high) if (entering * cut_at(rate)).sum() < wanted else (low, rate)
    rate = round(rate, 7)
    k = cut_at(rate)
    dop = np.round(entering * k, 2)
    give = np.round(entering - dop, 2)
    surplus = max(0.0, -wanted)
    missing = max(0.0, wanted - float(dop.sum())) if rate >= LIMIT else 0.0
    names = p[name].astype("string").fillna("").tolist() if name else [str(i + 1) for i in range(len(p))]
    table = gpd.GeoDataFrame({"parsel": pd.array(names, dtype="string"), "malik": p[owner].astype("string").fillna("").to_numpy() if owner else pd.array([""] * len(p), dtype="string"),
                              "tapu_alanı": title, "hesap_alanı": np.round(p.area.to_numpy(), 2), "giren_alan": entering, "önceki_oran": np.round(old * 100, 4), "DOP": dop,
                              "tahsis": give, "kamulaştırma": np.round(missing * give / give.sum(), 2) if missing else 0.0, "açıklama": pd.array(note, dtype="string")}, geometry=p.geometry.values, crs=p.crs)
    rows = [("Düzenleme alanı", zone.area, "m²"), ("Düzenlemeye giren parsel sayısı", float(len(p)), ""), ("Parsellerin düzenlemeye giren alanı", total, "m²"),
            ("Kapanan yol ve tescil dışı alan", unregistered, "m²"), ("İmar adalarının alanı", private, "m²"), ("Kamu alanı (yol, park ve benzeri)", need, "m²"),
            ("Kesilecek düzenleme ortaklık payı", max(0.0, wanted), "m²"), ("Düzenleme ortaklık payı oranı (DOPO)", rate, ""), ("Kesilen pay", float(dop.sum()), "m²"),
            ("Tahsis edilecek alan", float(give.sum()), "m²")]
    if missing:
        rows.append(("%45 sınırını aşan, kamu eliyle karşılanacak alan", missing, "m²"))
    if surplus:
        rows.append(("İhtiyaçtan fazla kapanan yol; idare adına tescil edilir", surplus, "m²"))
    if outside:
        rows.append(("Sınırın dışında kaldığı için alınmayan parsel sayısı", float(outside), ""))
    return table, rows, zone, ada


def _transport(size, room, cost):
    """Parselleri adalara en az taşımayla yerleştirir. Köşe çözümü olduğu için az sayıda parsel bölünür."""
    n, m = cost.shape
    if n * m > 1_500_000:
        raise PaftaError(f"{n} parsel ve {m} ada tek seferde dağıtılamayacak kadar çok. Düzenleme sahasını etaplara böl.")
    i, j = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    A = sparse.vstack([sparse.csr_matrix((np.ones(n * m), (i, np.arange(n * m))), (n, n * m)), sparse.csr_matrix((np.ones(n * m), (j, np.arange(n * m))), (m, n * m))])
    r = linprog(cost.ravel(), A_eq=A[:-1], b_eq=np.r_[size, room][:-1], bounds=(0, None), method="highs-ds")
    if r.status != 0:
        raise PaftaError("Dağıtım çözülemedi: " + r.message)
    return r.x.reshape(n, m)


def _long_side(poly):
    box = shapely.get_coordinates(shapely.minimum_rotated_rectangle(poly).exterior)
    a, b = box[1] - box[0], box[2] - box[1]
    a, b = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    return a / np.hypot(*a), float(np.hypot(*a)), float(np.hypot(*b))


def _strips(poly, areas, along):
    """Adayı uzun yönü boyunca verilen alanlara dilimler; ilk dilim `along` yönünün başındadır."""
    c = shapely.get_coordinates(poly.centroid)[0]
    turn = -math.degrees(math.atan2(along[1], along[0]))
    flat = shapely.affinity.rotate(shapely.affinity.translate(poly, -c[0], -c[1]), turn, origin=(0, 0))
    x0, y0, x1, y1 = flat.bounds
    cuts, done = [x0 - 1], 0.0
    for a in areas[:-1]:
        done += a
        lo, hi = cuts[-1], x1
        while hi - lo > 1e-9:
            mid = (lo + hi) / 2
            if flat.intersection(shapely.box(x0 - 1, y0 - 1, mid, y1 + 1)).area < done:
                lo = mid
            else:
                hi = mid
            if mid in (lo, hi) and hi - lo < 2e-9:
                break
        cuts.append((lo + hi) / 2)
    cuts.append(x1 + 1)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        g = flat.intersection(shapely.box(a, y0 - 1, b, y1 + 1))
        g = shapely.multipolygons([q for q in shapely.get_parts(g) if q.geom_type == "Polygon"]) if g.geom_type == "GeometryCollection" else g
        g = g.geoms[0] if g.geom_type == "MultiPolygon" and len(g.geoms) == 1 else g
        out.append(shapely.affinity.translate(shapely.affinity.rotate(g, -turn, origin=(0, 0)), c[0], c[1]))
    return out


def _bundles(parts, least):
    """Sıradaki payları parsellere toplar: [(alan, [pay])]. En küçük parselden küçük paylar komşusuyla hisselendirilir."""
    out = []
    for s in parts:
        out.append([s[1], [s]])
    while len(out) > 1:
        i = min(range(len(out)), key=lambda q: out[q][0])
        if out[i][0] >= least:
            break
        near = [q for q in (i - 1, i + 1) if 0 <= q < len(out)]
        j = min(near, key=lambda q: (out[q][0] >= least, out[q][0]))      # önce kendisi gibi küçük olanla
        a, b = sorted((i, j))
        out[a:b + 1] = [[out[a][0] + out[b][0], out[a][1] + out[b][1]]]
    return out


def distribute(table, zone, ada, rows, least=250.0, ada_name=None, layout=0, first_ada=101, by_owner=False):
    """Tahsis alanlarını imar adalarına dağıtır: (yeni parseller, dağıtım cetveli)."""
    room = ada.area.to_numpy()
    size = (table["tahsis"] - table["kamulaştırma"]).to_numpy("float64")
    seats, label = table.geometry.representative_point(), table["parsel"].tolist()
    extra = room.sum() - size.sum()
    if extra > max(1.0, 1e-4 * room.sum()):                       # fazla kapanan yol idareye kalır
        size, label = np.r_[size, extra], [*label, "İdare"]
        seats = pd.concat([seats, gpd.GeoSeries([zone.representative_point()], crs=seats.crs)], ignore_index=True)
    geo = [*table.geometry.values, *([None] * (len(size) - len(table)))]
    size = size * room.sum() / size.sum()                         # yuvarlama farkları
    cost = np.empty((len(size), len(room)))
    for j, g in enumerate(ada.geometry.values):
        cost[:, j] = shapely.distance(seats.values, g) + .05 * shapely.distance(seats.values, g.representative_point())
        for i, q in enumerate(geo):
            if q is not None and cost[i, j] < 2000:
                cost[i, j] -= 100 * shapely.intersection(q, g).area / q.area       # eski yerinin üstünde kalan öne geçer
    move = _transport(size, room, cost)
    move[move < .01] = 0
    names = ada[ada_name].astype("string").fillna("").tolist() if ada_name else [str(first_ada + j) for j in range(len(room))]
    group = [m if by_owner and m else f"\0{i}" for i, m in enumerate(table["malik"])] + ["\0idare"] * (len(size) - len(table))
    parcels, ledger = [], []
    for j, block in enumerate(ada.geometry.values):
        who = np.flatnonzero(move[:, j])
        if not len(who):
            continue
        along, long, wide = _long_side(block)
        across = np.array([-along[1], along[0]])
        mid = shapely.get_coordinates(block.centroid)[0]
        at = np.array([shapely.get_coordinates(seats.values[i])[0] - mid for i in who])
        parts, seen = [], {}
        for i, xy in zip(who, at):                                # (sıra anahtarı, alan, {parsel: alan}, yan)
            if group[i] in seen:
                s = seen[group[i]]
                s[1] += move[i, j]
                s[2][i] = move[i, j]
                continue
            seen[group[i]] = s = [float(xy @ along), float(move[i, j]), {i: float(move[i, j])}, float(xy @ across)]
            parts.append(s)
        parts.sort(key=lambda s: s[0])
        two = layout == 2 or (layout == 0 and wide >= 40 and len(_bundles(parts, least)) >= 4)
        sides = [parts]
        if two and block.geom_type == "Polygon" and len(parts) > 1:
            up, half = [], 0.0
            for s in sorted(parts, key=lambda s: -s[3]):          # alanın yarısı üst sıraya
                if half + s[1] / 2 <= room[j] / 2:
                    up.append(s)
                    half += s[1]
            down = [s for s in parts if not any(s is u for u in up)]
            if up and down and .25 < half / room[j] < .75:
                sides = [sorted(up, key=lambda s: s[0]), down]
        strips = [block] if len(sides) == 1 else _strips(block, [sum(s[1] for s in sides[1]), sum(s[1] for s in sides[0])], across)[::-1]
        if any(s.geom_type != "Polygon" for s in strips):
            sides, strips = [parts], [block]
        no = 0
        for turn, (side, strip) in enumerate(zip(sides, strips)):
            lots = _bundles(side, least)
            shapes = _strips(strip, [q[0] for q in lots], along)
            pairs = list(zip(lots, shapes))
            for lot, shape in (pairs[::-1] if turn else pairs):    # numaralar adayı dolanır
                no += 1
                held = {}
                for s in lot[1]:
                    for i, a in s[2].items():
                        held[i] = held.get(i, 0) + a
                area = round(shape.area, 2)
                pay = np.array([round(a * 100) for a in held.values()], dtype=np.int64)
                pay[pay.argmax()] += round(area * 100) - pay.sum()
                step = math.gcd(*[int(q) for q in pay]) if len(pay) > 1 else int(pay[0])
                step = math.gcd(step, 100) if len(pay) > 1 else step
                parcels.append((names[j], str(no), area, len(held), ", ".join(label[i] for i in held), "en küçük parselden küçük" if area < least - .5 else "", shape))
                for i, q in zip(held, pay):
                    src = table.iloc[i] if i < len(table) else None
                    ledger.append((label[i], "" if src is None else src["malik"], np.nan if src is None else src["giren_alan"], np.nan if src is None else src["DOP"],
                                   np.nan if src is None else src["tahsis"], names[j], str(no), area, q / 100, "tam" if len(pay) == 1 else f"{q // step}/{pay.sum() // step}"))
    text = lambda v: pd.array([str(x) for x in v], dtype="string")
    new = gpd.GeoDataFrame({"ada": text(q[0] for q in parcels), "parsel": text(q[1] for q in parcels), "alan": [q[2] for q in parcels], "hissedar": [q[3] for q in parcels],
                            "eski_parseller": text(q[4] for q in parcels), "uyarı": text(q[5] for q in parcels)}, geometry=[q[6] for q in parcels], crs=ada.crs)
    cols = ["eski_parsel", "malik", "giren_alan", "DOP", "tahsis", "yeni_ada", "yeni_parsel", "yeni_parsel_alanı", "hisse_alanı", "hisse"]
    book = pd.DataFrame(ledger, columns=cols)
    for c in ("eski_parsel", "malik", "yeni_ada", "yeni_parsel", "hisse"):
        book[c] = book[c].astype("string")
    order = {l: i for i, l in enumerate(label)}
    return new, book.sort_values("eski_parsel", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
