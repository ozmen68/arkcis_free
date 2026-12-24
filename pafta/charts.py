"""Grafik hesapları. Her grafik, hangi kayıtlardan oluştuğunu bilen işaretlerden kurulur; çizim ve seçim chartui'dedir."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import core, timestat
from .core import PaftaError

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER, OTHER_COLOR, EMPTY = "Diğer", "#9aa3ab", "(boş)"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
MEASURES = {"Kayıt sayısı": "count", "Toplam": "sum", "Ortalama": "mean", "Ortanca": "median", "En küçük": "min", "En büyük": "max"}
PARTS = {"ay": 12, "haftanın günü": 7, "saat": 24, "yıl": None}
MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
DAYS = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
MAX_BARS, MAX_CELLS = 40, 60


@dataclass
class Mark:
    """x0-x1, y0-y1: veri biriminde kutu. rows: katmandaki satır numaraları."""
    box: tuple
    rows: np.ndarray
    tip: str
    color: str = COLORS[0]
    label: str = ""


@dataclass
class Plot:
    kind: str
    title: str
    x_name: str
    y_name: str
    x: tuple                                    # ("num", alt, üst) | ("time", alt, üst) | ("cat", adlar)
    y: tuple
    table: pd.DataFrame
    marks: list = field(default_factory=list)
    points: tuple | None = None                 # x, y, satırlar, renk sırası, renkler
    lines: list = field(default_factory=list)   # (ad, renk, x, y)
    refs: list = field(default_factory=list)    # ("x" ya da "y", değer, metin) | ("line", x, y, metin)
    boxes: list = field(default_factory=list)   # yer, alt bıyık, Ç1, ortanca, Ç3, üst bıyık
    legend: list = field(default_factory=list)  # (ad, renk)
    note: str = ""


def numbers(gdf, name):
    v = pd.to_numeric(gdf[name], errors="coerce").to_numpy("float64", na_value=np.nan)
    return np.where(np.isfinite(v), v, np.nan)


def names_of(gdf, name):
    """Kategori adları; tam sayılar ondalıksız yazılır."""
    s = gdf[name]
    if pd.api.types.is_float_dtype(s.dtype) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")
    return s.astype("string").fillna(EMPTY).to_numpy(dtype=object)


def _natural(names):
    try:
        return sorted(names, key=lambda n: (n in (EMPTY, OTHER), float(n)) if n not in (EMPTY, OTHER) else (True, 0.0))
    except ValueError:
        return sorted(names, key=lambda n: (n in (EMPTY, OTHER), core.sort_key(n)))


def _groups(gdf, split, most):
    """Bölme alanı: en kalabalık `most` değer kalır, gerisi Diğer olur. Renk değere bağlıdır."""
    if not split:
        return np.full(len(gdf), "", dtype=object), [("", COLORS[0])]
    g = names_of(gdf, split)
    top = pd.Series(g).value_counts().index[:most]
    out = np.where(np.isin(g, top), g, OTHER)
    look = [(n, COLORS[i]) for i, n in enumerate(_natural(top))]
    return out, look + ([(OTHER, OTHER_COLOR)] if (out == OTHER).any() and OTHER not in top else [])


def _span(v, zero=False, room=.05):
    low, high = float(np.nanmin(v)), float(np.nanmax(v))
    if zero:
        low, high = min(low, 0.0), max(high, 0.0)
    pad = (high - low) * room or abs(high) * .1 or 1.0
    return low if zero and low == 0 else low - pad, high if zero and high == 0 else high + pad


def _measure(how, v):
    if how == "count":
        return float(len(v))
    v = v[np.isfinite(v)]
    return float(getattr(np, how)(v)) if len(v) else np.nan


def _num(v):
    return core._number(float(v))


def _value(how, value):
    if how != "count" and not value:
        raise PaftaError("Bu ölçü için sayısal bir alan seç.")
    name = next(k for k, m in MEASURES.items() if m == how)
    return name if how == "count" else f"{value} ({name.lower()})"


def _need(ok, least=2):
    rows = np.flatnonzero(ok)
    if len(rows) < least:
        raise PaftaError("Grafik için yeterli dolu değer yok.")
    return rows


def histogram(gdf, x, bins=0):
    v = numbers(gdf, x)
    rows = _need(np.isfinite(v))
    u = v[rows]
    if u.min() == u.max():
        raise PaftaError("Bütün değerler aynı; dağılım çizilemez.")
    if bins:
        edges = np.linspace(u.min(), u.max(), int(bins) + 1)
    else:               # Freedman-Diaconis, yuvarlak aralıkla
        iqr = np.subtract(*np.percentile(u, [75, 25]))
        wide = 2 * iqr / len(u) ** (1 / 3) if iqr > 0 else (u.max() - u.min()) / 20
        wide = core.round_step(max(wide, (u.max() - u.min()) / 60))
        if (u % 1 == 0).all():      # tam sayılar aralık ortasında bölünmez
            wide = 1.0 if u.max() - u.min() <= 30 else max(1.0, wide)
        edges = np.arange(np.floor(u.min() / wide), np.floor(u.max() / wide) + 2) * wide
    k = np.clip(np.searchsorted(edges, u, "right") - 1, 0, len(edges) - 2)
    marks, table = [], []
    for i in range(len(edges) - 1):
        hit = rows[k == i]
        table.append((edges[i], edges[i + 1], len(hit)))
        if len(hit):
            marks.append(Mark((edges[i], edges[i + 1], 0, len(hit)), hit, f"{_num(edges[i])} - {_num(edges[i + 1])}\n{core.fmt(len(hit), 0)} kayıt"))
    top = max(len(m.rows) for m in marks)
    return Plot("hist", f"{x} dağılımı", x, "Kayıt sayısı", ("num", edges[0], edges[-1]), ("num", 0, top * 1.08), pd.DataFrame(table, columns=["alt", "üst", "sayı"]), marks,
                refs=[("x", float(u.mean()), f"Ortalama {_num(u.mean())}"), ("x", float(np.median(u)), f"Ortanca {_num(np.median(u))}")],
                note=f"{core.fmt(len(u), 0)} kayıt. Standart sapma {_num(u.std(ddof=1))}, çarpıklık {_num(stats.skew(u))}.")


def bars(gdf, x, how="count", value=None, split=None, by_name=False):
    name = _value(how, value)
    cat, v = names_of(gdf, x), numbers(gdf, value) if how != "count" else np.ones(len(gdf))
    rows = _need(np.isfinite(v), 1)
    if split and how not in ("count", "sum"):
        raise PaftaError("Parçalara bölmek yalnızca kayıt sayısı ve toplam için anlamlıdır.")
    part, look = _groups(gdf.iloc[rows], split, len(COLORS))
    cat, v = cat[rows], v[rows]
    score = pd.Series(v).groupby(cat).agg(how if how != "count" else "size")
    order = list(score.sort_values(ascending=False, kind="stable").index)
    left = 0
    if len(order) > MAX_BARS:
        left = len(order) - MAX_BARS + 1
        cat = np.where(np.isin(cat, order[:MAX_BARS - 1]), cat, OTHER)
        order = order[:MAX_BARS - 1] + [OTHER]
    if by_name:
        order = _natural(order)
    marks, table, ends = [], [], [0.0]
    if split and (v < 0).any():
        raise PaftaError("Eksi değerler parçalara bölünerek üst üste çizilemez.")
    for i, c in enumerate(order):
        at = 0.0
        for g, colour in look:
            hit = (cat == c) & (part == g)
            if not hit.any():
                continue
            n = _measure(how, v[hit])
            table.append((c, g, n) if split else (c, n))
            marks.append(Mark((at, at + n, i, i + 1), rows[hit], f"{c}" + (f" · {g}" if split else "") + f"\n{name}: {_num(n)}", colour, "" if split else _num(n)))
            at += n
            ends.append(at)
    title = f"{name}, {x} alanına göre"
    return Plot("bar", title, name, x, ("num", *_span(np.array(ends), True)), ("cat", order), pd.DataFrame(table, columns=["değer", "bölüm", name] if split else ["değer", name]), marks,
                legend=look if split else [], note=f"En küçük {left} kategori “{OTHER}” altında toplandı." if left else "")


def scatter(gdf, x, y, split=None, trend=True):
    a, b = numbers(gdf, x), numbers(gdf, y)
    rows = _need(np.isfinite(a) & np.isfinite(b), 3)
    part, look = _groups(gdf.iloc[rows], split, 3)
    a, b = a[rows], b[rows]
    colour = np.array([next(i for i, (n, _) in enumerate(look) if n == g) for g in part])
    refs, note = [], f"{core.fmt(len(rows), 0)} kayıt."
    if a.std() and b.std():
        fit = stats.linregress(a, b)
        rank = stats.spearmanr(a, b).statistic
        note += f" R² {core.fmt(fit.rvalue**2, 3)}, korelasyon {core.fmt(fit.rvalue, 3)}, sıra korelasyonu {core.fmt(rank, 3)}."
        if trend:
            ends = np.array([a.min(), a.max()])
            sign = "+" if fit.slope >= 0 else "-"
            refs = [("line", ends, fit.intercept + fit.slope * ends, f"{y} = {fit.intercept:.4g} {sign} {abs(fit.slope):.4g} · {x}".replace(".", ","))]
    return Plot("scatter", f"{y} ile {x}", x, y, ("num", *_span(a)), ("num", *_span(b)), pd.DataFrame({x: a, y: b, **({split: part} if split else {})}) if x != y else pd.DataFrame({x: a}),
                points=(a, b, rows, colour, [c for _, c in look]), refs=refs, legend=look if split else [], note=note)


def over_time(gdf, x, step="Ay", every=1, how="count", value=None, split=None):
    name = _value(how, value)
    t, v = timestat.times(gdf[x]), numbers(gdf, value) if how != "count" else np.ones(len(gdf))
    rows = _need(t.notna().to_numpy() & np.isfinite(v))
    part, look = _groups(gdf.iloc[rows], split, len(COLORS))
    t, v = t.iloc[rows], v[rows]
    edges = timestat.steps(t.min(), t.max(), step, every)
    if len(edges) < 3:
        raise PaftaError("Bu adımla tek bir zaman dilimi oluşuyor. Daha kısa bir adım seç.")
    k, at = edges.searchsorted(t, "right") - 1, edges[:-1].to_numpy().astype("datetime64[s]").astype("float64")
    marks, table, lines = [], [], []
    ends = edges.to_numpy().astype("datetime64[s]").astype("float64")
    for g, colour in look:
        ys = np.full(len(at), 0.0 if how in ("count", "sum") else np.nan)
        for i in range(len(at)):
            hit = (k == i) & (part == g)
            if hit.any():
                ys[i] = _measure(how, v[hit])
                day = edges[i].strftime("%d.%m.%Y %H:%M" if step == "Saat" else "%d.%m.%Y")
                marks.append(Mark((at[i], ends[i + 1], ys[i], ys[i]), rows[hit], f"{day}" + (f" · {g}" if split else "") + f"\n{name}: {_num(ys[i])}", colour))
            table.append((edges[i], g, ys[i]) if split else (edges[i], ys[i]))
        lines.append((g, colour, at, ys))
    every_y = np.concatenate([l[3] for l in lines])
    return Plot("line", f"Zamana göre {name.lower() if how == 'count' else name}", x, name, ("time", at[0], at[-1]), ("num", *_span(every_y, how in ("count", "sum"))),
                pd.DataFrame(table, columns=["başlangıç", split, name] if split else ["başlangıç", name]), marks, lines=lines, legend=look if split else [],
                note="İlk ve son adım takvime göre eksik olabilir.")


def box_plot(gdf, value, x=None):
    v = numbers(gdf, value)
    rows = _need(np.isfinite(v))
    cat = names_of(gdf, x)[rows] if x else np.full(len(rows), "Tümü", dtype=object)
    v, note = v[rows], ""
    count = pd.Series(cat).value_counts()
    order = _natural(count.index[:MAX_BARS])
    if len(count) > MAX_BARS:
        note = f"En kalabalık {MAX_BARS} kategori gösteriliyor; {len(count) - MAX_BARS} kategori çizilmedi."
    marks, boxes, table, far = [], [], [], []
    for i, c in enumerate(order):
        hit = np.flatnonzero(cat == c)
        q1, mid, q3 = np.percentile(v[hit], [25, 50, 75])
        inside = v[hit][(v[hit] >= q1 - 1.5 * (q3 - q1)) & (v[hit] <= q3 + 1.5 * (q3 - q1))]
        low, high = inside.min(), inside.max()
        out = hit[(v[hit] < low) | (v[hit] > high)]
        boxes.append((i, low, q1, mid, q3, high))
        far += [(v[j], i + .5, rows[j]) for j in out]
        table.append((c, len(hit), low, q1, mid, q3, high, len(out)))
        marks.append(Mark((q1, q3, i, i + 1), rows[hit], f"{c}\nOrtanca {_num(mid)}\nÇeyrekler {_num(q1)} - {_num(q3)}\n{core.fmt(len(hit), 0)} kayıt, {len(out)} aykırı"))
    pts = tuple(np.array(c) for c in zip(*far)) if far else None
    return Plot("box", f"{value} dağılımı" + (f", {x} alanına göre" if x else ""), value, x or "", ("num", *_span(v)), ("cat", order),
                pd.DataFrame(table, columns=[x or "grup", "kayıt", "alt", "Ç1", "ortanca", "Ç3", "üst", "aykırı"]), marks, boxes=boxes,
                points=(*pts, np.zeros(len(far), int), [COLORS[0]]) if pts else None, note=note)


def normal_qq(gdf, x):
    v = numbers(gdf, x)
    rows = _need(np.isfinite(v), 3)
    rows = rows[np.argsort(v[rows], kind="stable")]
    y = v[rows]
    if y[0] == y[-1]:
        raise PaftaError("Bütün değerler aynı; dağılım çizilemez.")
    q = stats.norm.ppf((np.arange(1, len(y) + 1) - .5) / len(y))
    ends = q[[0, -1]]
    w = stats.shapiro(y[:: max(1, len(y) // 5000)])
    return Plot("qq", f"{x}: normal dağılıma uygunluk", "Normal dağılım çeyreği", x, ("num", *_span(q)), ("num", *_span(y)), pd.DataFrame({"çeyrek": q, x: y}),
                points=(q, y, rows, np.zeros(len(y), int), [COLORS[0]]), refs=[("line", ends, y.mean() + y.std(ddof=1) * ends, "Normal dağılım")],
                note=f"Shapiro-Wilk p {'< 0,001' if w.pvalue < .001 else core.fmt(w.pvalue, 3)}: " + ("normal dağılmıyor." if w.pvalue < .05 else "normal dağılımdan ayırt edilemiyor."))


def _axis(gdf, name, part):
    """Isı tablosu ekseni: alanın kendisi ya da tarihin bir parçası. (her satırın sırası, adlar)"""
    if part:
        t = timestat.times(gdf[name])
        if part == "yıl":
            y = t.dt.year
            low, high = int(y.min()), int(y.max())
            names = [str(n) for n in range(low, high + 1)]
            k = y - low
        else:
            k = {"ay": t.dt.month - 1, "haftanın günü": t.dt.dayofweek, "saat": t.dt.hour}[part]
            names = {"ay": MONTHS, "haftanın günü": DAYS, "saat": [f"{h:02d}" for h in range(24)]}[part]
        k = k.fillna(-1).to_numpy("int64")
    else:
        g = names_of(gdf, name)
        names = _natural(pd.Series(g).value_counts().index[:MAX_CELLS])
        at = {n: i for i, n in enumerate(names)}
        k = np.array([at.get(n, -1) for n in g])
    if len(names) > MAX_CELLS:
        raise PaftaError(f"Eksende {len(names)} değer var; en fazla {MAX_CELLS} olabilir.")
    return k, list(names)


def heat(gdf, x, y, x_part=None, y_part=None, how="count", value=None):
    name = _value(how, value)
    (i, across), (j, down) = _axis(gdf, x, x_part), _axis(gdf, y, y_part)
    v = numbers(gdf, value) if how != "count" else np.ones(len(gdf))
    rows = _need((i >= 0) & (j >= 0) & np.isfinite(v), 1)
    cell = pd.Series(rows).groupby(j[rows] * len(across) + i[rows])
    found = [(int(k) % len(across), int(k) // len(across), g.to_numpy()) for k, g in cell]
    seen = np.array([_measure(how, v[r]) for *_, r in found])
    low, high = (min(0, seen.min()) if how in ("count", "sum") else seen.min()), seen.max()
    shade = np.clip(((seen - low) / ((high - low) or 1) * len(RAMP)).astype(int), 0, len(RAMP) - 1)
    marks = [Mark((a, a + 1, b, b + 1), r, f"{down[b]} · {across[a]}\n{name}: {_num(n)}", RAMP[s], _num(n)) for (a, b, r), n, s in zip(found, seen, shade)]
    hidden = len(gdf) - len(rows)
    side = lambda f, p: f"{f} ({p})" if p else f
    return Plot("heat", f"{name}: {side(y, y_part)} ve {side(x, x_part)}", side(x, x_part), side(y, y_part), ("cat", across), ("cat", down),
                pd.DataFrame([(down[b], across[a], n) for (a, b, _), n in zip(found, seen)], columns=["satır", "sütun", name]), marks,
                legend=[(_num(low), RAMP[0]), (_num(high), RAMP[-1])], note=f"{core.fmt(hidden, 0)} kayıt boş ya da gösterilmeyen kategoride." if hidden else "")
