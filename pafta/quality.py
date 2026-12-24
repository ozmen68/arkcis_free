"""Veri kalitesi: kaydedilip yeniden çalıştırılabilen kurallar, hata katmanı ve rapor."""
import datetime
import html
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import core, edit, network, topology
from .core import PaftaError

LEVELS = ("Hata", "Uyarı")
# tür: (grup, başlık, [(anahtar, etiket, girdi türü, varsayılan)])
KINDS = {
    "required": ("Öznitelik", "Alan boş olmamalı", [("field", "Alan", "field", None)]),
    "unique": ("Öznitelik", "Değer yinelenmemeli", [("field", "Alan", "field", None)]),
    "range": ("Öznitelik", "Sayı aralıkta olmalı", [("field", "Alan", "field", None), ("low", "En küçük (boş: sınırsız)", "text", ""), ("high", "En büyük (boş: sınırsız)", "text", "")]),
    "codes": ("Öznitelik", "Değer listede olmalı", [("field", "Alan", "field", None), ("values", "Değerler (noktalı virgülle ayır)", "text", "")]),
    "pattern": ("Öznitelik", "Metin kalıba uymalı", [("field", "Alan", "field", None), ("pattern", "Kalıp (0: rakam, A: harf, *: her şey)", "text", "")]),
    "domain": ("Öznitelik", "Veritabanı değer kurallarına uymalı", []),
    "reference": ("Öznitelik", "Değer başka katmanda bulunmalı", [("field", "Alan", "field", None), ("other", "Diğer katman", "layer", None), ("key", "Diğer katmandaki alan", "text", "")]),
    "expr": ("Öznitelik", "Koşul sağlanmalı", [("expr", "Koşul, örnek: [bitiş] >= [başlangıç]", "text", "")]),
    "present": ("Geometri", "Geometri boş olmamalı", []),
    "single": ("Geometri", "Tek parçalı olmalı", []),
    "size": ("Geometri", "Alan ya da uzunluk en az", [("least", "Sınır (m² ya da m)", "text", "1")]),
    "spike": ("Geometri", "Sivri köşe olmamalı", [("angle", "En küçük açı (derece)", "text", "5")]),
    **{f"topo_{k}": ("Topoloji", title, [("other", "Diğer katman", "layer", None)] if other else []) for k, (title, _, other) in topology.RULES.items()},
}


def rule(layer, kind, level="Hata", on=True, **args):
    return {"layer": layer, "kind": kind, "level": level, "on": on, "args": args}


def describe(r):
    a, title = r["args"], KINDS[r["kind"]][1]
    more = {"range": f"{a.get('low') or '…'} – {a.get('high') or '…'}", "codes": a.get("values"), "pattern": a.get("pattern"), "expr": a.get("expr"),
            "reference": f"{a.get('other')} / {a.get('key')}", "size": a.get("least"), "spike": f"{a.get('angle')}°"}.get(r["kind"]) or (a.get("other") if "other" in a else "")
    return f"{a['field'] + ': ' if a.get('field') else ''}{title}{f' ({more})' if more else ''}"


def _number(text, name):
    if str(text).strip() == "":
        return None
    try:
        return core.to_float(str(text))
    except ValueError as exc:
        raise PaftaError(f"{name} bir sayı olmalı.") from exc


def _mask(pattern):
    if not pattern:
        raise PaftaError("Kalıp boş.")
    return re.compile("".join({"0": r"\d", "A": r"[^\W\d_]", "*": ".*"}.get(c, re.escape(c)) for c in re.sub(r"\*+", "*", pattern)), re.DOTALL)


def _find(layers, name):
    hit = [l for l in layers if l.name == name]
    if not hit:
        raise PaftaError(f"“{name}” katmanı haritada yok.")
    return hit[0]


def _texts(s):
    if pd.api.types.is_float_dtype(s.dtype) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")
    return s.astype("string").str.strip()


def _spikes(geoms, least):
    """Komşu kenarları arasındaki açı `least` dereceden küçük köşeler: (nokta, satır)"""
    parts, own = shapely.get_parts(geoms, return_index=True)
    poly = shapely.get_type_id(parts) == 3
    rings, ro = shapely.get_rings(parts[poly], return_index=True)
    lines = np.concatenate([rings, parts[shapely.get_type_id(parts) == 1]])
    owner, closed = np.concatenate([own[poly][ro], own[shapely.get_type_id(parts) == 1]]), len(rings)
    xy, k = shapely.get_coordinates(lines, return_index=True)
    if not len(xy):
        return [], []
    keep = np.r_[True, (np.abs(np.diff(xy, axis=0)).sum(1) > 0) | (np.diff(k) != 0)]       # üst üste köşeler
    xy, k = xy[keep], k[keep]
    first = np.r_[True, np.diff(k) != 0]
    last = np.r_[np.diff(k) != 0, True]
    i = np.arange(len(xy))
    before, after = i - 1, i + 1
    start, end = np.flatnonzero(first), np.flatnonzero(last)
    ring = k[start] < closed
    use = ~(first | last)
    use[start[ring]] = True             # halkanın başlangıç köşesi
    before[start[ring]] = end[ring] - 1
    use[start[ring & (end - start < 2)]] = False
    j = i[use]
    a, b = xy[before[j]] - xy[j], xy[after[j]] - xy[j]
    size = np.hypot(*a.T) * np.hypot(*b.T)
    angle = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.where(size > 0, size, 1), -1, 1)))
    bad = j[(angle < least) & (size > 0)]
    return list(shapely.points(xy[bad])), owner[k[bad]]


def run_rule(layers, r):
    """Kurala uymayanlar: (satır, değer, geometri ya da None) listesi ve denetlenen kayıt sayısı."""
    if r["kind"] not in KINDS:
        raise PaftaError("Bilinmeyen kural.")
    layer, kind, a = _find(layers, r["layer"]), r["kind"], r["args"]
    if layer.gdf is None:
        raise PaftaError("Raster katmanda bu denetim yapılamaz.")
    g, n = layer.gdf, len(layer.gdf)
    group = KINDS[kind][0]
    if group != "Öznitelik" and layer.kind != "vector":
        raise PaftaError("Katmanda geometri yok.")
    if a.get("field") is not None or any(k == "field" for k, *_ in KINDS[kind][2]):
        if a.get("field") not in layer.fields:
            raise PaftaError(f"“{a.get('field')}” alanı yok.")
        s = g[a["field"]]
        text = _texts(s)
        empty = (text.isna() | (text == "")).to_numpy(bool)

    def rows(mask, values=None):
        return [(int(i), "" if values is None or pd.isna(values.iloc[i]) else str(values.iloc[i]), None) for i in np.flatnonzero(mask)]
    if kind == "required":
        return rows(empty), n
    if kind == "unique":
        return rows(text.duplicated(keep=False).to_numpy(bool) & ~empty, text), n
    if kind == "range":
        low, high = _number(a.get("low", ""), "En küçük"), _number(a.get("high", ""), "En büyük")
        if low is None and high is None:
            raise PaftaError("Aralık için en az bir sınır gir.")
        v = pd.to_numeric(s, errors="coerce").to_numpy("float64", na_value=np.nan)
        with np.errstate(invalid="ignore"):
            bad = np.isnan(v) | (False if low is None else v < low) | (False if high is None else v > high)
        return rows(bad & ~empty, text), n
    if kind == "codes":
        want = {v.strip() for v in str(a.get("values", "")).split(";") if v.strip()}
        if not want:
            raise PaftaError("En az bir değer yaz.")
        return rows(~text.isin(want).to_numpy(bool) & ~empty, text), n
    if kind == "pattern":
        want = _mask(a.get("pattern", ""))
        return rows(np.array([not e and not want.fullmatch(t) for t, e in zip(text.fillna(""), empty)], bool), text), n
    if kind == "domain":
        if not layer.rules:
            raise PaftaError("Katmanın veritabanında değer kuralı yok.")
        return rows(layer.rule_problems()), n
    if kind == "reference":
        other = _find(layers, a.get("other"))
        if other.gdf is None or a.get("key") not in other.fields:
            raise PaftaError(f"“{a.get('other')}” katmanında “{a.get('key')}” alanı yok.")
        return rows(~text.isin(set(_texts(other.gdf[a["key"]]).dropna())).to_numpy(bool) & ~empty, text), n
    if kind == "expr":
        ok = edit.evaluate(g, a.get("expr", ""))
        if str(getattr(ok, "dtype", "")).lower() not in ("bool", "boolean"):
            raise PaftaError("Koşul doğru ya da yanlış üretmeli. Örnek: [bitiş] >= [başlangıç]")
        return rows(~pd.Series(ok).fillna(False).to_numpy(bool)), n

    geoms = g.geometry.to_numpy(object)
    there = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    if kind == "present":
        return rows(~there), n
    if kind == "single":
        count = shapely.get_num_geometries(geoms)
        return rows(there & (count > 1), pd.Series(count).astype(str) + " parça"), n
    if kind == "size":
        least = _number(a.get("least", ""), "Sınır")
        if least is None:
            raise PaftaError("Sınır gir.")
        metric = g.geometry if g.crs is None else g.geometry.to_crs(network.work_crs(g))
        dim = shapely.get_dimensions(geoms)
        size = np.where(dim == 2, metric.area, metric.length)
        return rows(there & (dim > 0) & (size < least), pd.Series([core._number(float(v)) if np.isfinite(v) else "" for v in size])), n
    if kind == "spike":
        least = _number(a.get("angle", ""), "Açı")
        if least is None or not 0 < least < 180:
            raise PaftaError("Açı 0 ile 180 arasında olmalı.")
        use = np.flatnonzero(there)
        pts, own = _spikes(geoms[use], least)
        return [(int(use[i]), "", p) for p, i in zip(pts, own)], n
    key = kind.removeprefix("topo_")
    if key not in topology.rules_for(layer):
        raise PaftaError("Bu topoloji kuralı katmanın geometri türüne uymuyor.")
    other = _find(layers, a["other"]) if topology.RULES[key][2] else None
    if other is not None and other.gdf is not None and other.crs is not None and g.crs is not None and other.crs != g.crs:
        twin = other.snapshot()
        twin.set_data(other.gdf.to_crs(g.crs))
        other = twin
    e = topology.check(layer, [key], other)
    return [(int(i) - 1, "" if pd.isna(j) else f"Diğer kayıt: {j}", p) for i, j, p in zip(e["kayıt"], e["diğer_kayıt"], e.geometry)], n


def run(layers, rules, crs, report=lambda *_: None):
    """(hata tablosu, özet). Çalıştırılamayan kural özette gerekçesiyle durur; diğerleri sürer."""
    active = [r for r in rules if r["on"]]
    if not active:
        raise PaftaError("Çalıştırılacak kural yok.")
    found, summary = [], []
    for k, r in enumerate(active, 1):
        text = describe(r)
        report(k, len(active), text)
        try:
            bad, n = run_rule(layers, r)
        except PaftaError as exc:
            summary.append({"katman": r["layer"], "kural": text, "önem": r["level"], "denetlenen": 0, "hatalı": pd.NA, "sonuç": f"Çalışmadı: {exc}"})
            continue
        layer = _find(layers, r["layer"])
        rows = len({i for i, *_ in bad})
        summary.append({"katman": r["layer"], "kural": text, "önem": r["level"], "denetlenen": n, "hatalı": rows, "sonuç": "Geçti" if not bad else "Kaldı"})
        if bad:
            i = [b[0] for b in bad]
            own = layer.gdf.geometry.iloc[i].to_numpy(object) if layer.kind == "vector" else np.full(len(i), None, object)
            geo = gpd.GeoSeries([p if p is not None else o for (_, _, p), o in zip(bad, own)], crs=layer.gdf.crs)
            if crs is not None and geo.crs is not None and geo.crs != crs:
                geo = geo.to_crs(crs)
            elif geo.crs is None:
                geo = geo.set_crs(crs)
            found.append(gpd.GeoDataFrame({"katman": r["layer"], "kural": text, "önem": r["level"], "kayıt": np.array(i, "int64") + 1, "değer": [b[1] for b in bad], "durum": "açık"}, geometry=geo))
    empty = gpd.GeoDataFrame({c: [] for c in ("katman", "kural", "önem", "kayıt", "değer", "durum")}, geometry=[], crs=crs)
    s = pd.DataFrame(summary)
    s["hatalı"] = s["hatalı"].astype("Int64")
    return (pd.concat(found, ignore_index=True) if found else empty), s


def report_html(title, summary, errors, when=None):
    """Yazdırılabilir rapor. En çok 500 hata satırı yazılır."""
    e, when = html.escape, when or datetime.datetime.now()
    failed, broken = int((summary["sonuç"] == "Kaldı").sum()), int(summary["hatalı"].isna().sum())
    head = f"{len(summary)} kuraldan {len(summary) - failed - broken} tanesi geçti, {failed} tanesi kaldı" + (f", {broken} tanesi çalışmadı" if broken else "") + "."

    def table(frame):
        cells = "".join("<tr>" + "".join(f"<td>{'' if pd.isna(v) else e(str(v))}</td>" for v in row) + "</tr>" for row in frame.itertuples(index=False))
        return "<table><thead><tr>" + "".join(f"<th>{e(str(c).capitalize())}</th>" for c in frame.columns) + f"</tr></thead><tbody>{cells}</tbody></table>"
    rows = errors.drop(columns=errors.geometry.name)
    more = f"<p>İlk 500 satır gösteriliyor; toplam {core.fmt(len(rows), 0)} hata var.</p>" if len(rows) > 500 else ""
    return (f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{e(title)}</title><style>'
            "body{font:14px/1.5 system-ui,'Segoe UI',sans-serif;color:#1c2430;max-width:1100px;margin:32px auto;padding:0 20px}h1{font-size:22px}h2{font-size:16px;margin-top:28px}"
            "table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #d9dfe4;vertical-align:top;overflow-wrap:anywhere}th{background:#eef2f5}"
            f"</style></head><body><h1>{e(title)}</h1><p>{when:%d.%m.%Y %H:%M}. {head}</p><h2>Kurallar</h2>{table(summary)}"
            + (f"<h2>Hatalar</h2>{more}{table(rows.head(500))}" if len(rows) else "") + "</body></html>")


def save(rules, path):
    try:
        Path(path).write_text(json.dumps({"pafta_kurallar": 1, "kurallar": rules}, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as exc:
        raise PaftaError(f"Kurallar yazılamadı: {exc}") from exc


def clean(items):
    """Dosyadan ya da projeden gelen kuralları denetler."""
    out = []
    for r in items if isinstance(items, list) else []:
        if isinstance(r, dict) and r.get("kind") in KINDS and isinstance(r.get("args"), dict) and isinstance(r.get("layer"), str):
            out.append(rule(r["layer"], r["kind"], r.get("level") if r.get("level") in LEVELS else LEVELS[0], bool(r.get("on", True)), **{str(k): v for k, v in r["args"].items()}))
    return out


def load(path):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        items = body["kurallar"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PaftaError("Bu dosya bir kural listesi değil.") from exc
    return clean(items)
