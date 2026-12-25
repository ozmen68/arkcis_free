"""Yer, koordinat ve kayıt arama; yer imleri."""
import re

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError, ProjError

from .core import PaftaError, fold

# K kuzey, G güney, D doğu, B batı; W ve S de tanınır. E: East, N: North
SIDES = {"K": ("y", 1), "N": ("y", 1), "G": ("y", -1), "S": ("y", -1), "D": ("x", 1), "E": ("x", 1), "B": ("x", -1), "W": ("x", -1)}
NUMBER = r"[-+]?\d+(?:[.,]\d+)?"
_BODY = rf"({NUMBER})\s*(?:°|º)?\s*(?:({NUMBER})\s*['′’]\s*)?(?:({NUMBER})\s*(?:\"|″|”|'')\s*)?"
PREFIX, SUFFIX = re.compile(rf"([KNGSDEBW])\s*{_BODY}()"), re.compile(rf"(){_BODY}([KNGSDEBW])?")


def _f(text):
    return float(text.replace(",", "."))


def _pair(text):
    """Aralarında boşluk, virgül ya da noktalı virgül olan iki sayı. Ondalık virgül de olabilir: 39,92 32,85"""
    text = text.strip()
    for pattern in (rf"({NUMBER})\s*;\s*({NUMBER})", r"([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)", rf"({NUMBER})\s*,?\s+({NUMBER})",
                    r"([-+]?\d+,\d+)\s*,\s*([-+]?\d+,\d+)"):
        m = re.fullmatch(pattern, text)
        if m:
            return _f(m[1]), _f(m[2])
    return None


def parse_point(text, crs=None):
    """Yazıdan (boylam, enlem, açıklama); koordinat değilse None.

    Tanınanlar: 39.92, 32.85 · 39°55'12\"K 32°51'0\"D · 36T 486000 4420000 · harita sistemindeki sağa ve yukarı değer · harita bağlantısı."""
    text = str(text).strip()
    m = re.search(r"@(-?\d+\.\d+),(-?\d+\.\d+)", text) or re.search(r"[?&](?:q|query|ll|mlat)=(-?\d+\.\d+)(?:,|%2C|&mlon=)(-?\d+\.\d+)", text) or re.search(r"#map=[\d.]+/(-?\d+\.\d+)/(-?\d+\.\d+)", text)
    if "://" in text:
        return _degrees(float(m[1]), float(m[2])) if m else None
    m = re.fullmatch(rf"(\d{{1,2}})\s*([C-HJ-NP-X])\s+(?:[DE]\s*)?({NUMBER})\s*[,;\s]\s*(?:[KN]\s*)?({NUMBER})", text, re.I)
    if m and 1 <= int(m[1]) <= 60:
        zone, south = int(m[1]), m[2].upper() < "N"
        return _from(CRS.from_epsg((32700 if south else 32600) + zone), _f(m[3]), _f(m[4]), f"UTM {zone}{m[2].upper()}")
    if re.search(r"[°º'′’\"″]", text) or re.search(r"\d\s*[KNGSDEBW]\b", text, re.I) or re.match(r"[KNGSDEBW]\s*\d", text, re.I):
        got = _dms(text)
        if got:
            return got
    pair = _pair(text)
    if pair is None:
        return None
    a, b = pair
    if abs(a) <= 90 and abs(b) <= 180:
        return _degrees(a, b)
    if abs(a) <= 180 and abs(b) <= 90:          # yalnızca boylam, enlem olabilir
        return _degrees(b, a)
    if crs is None or crs.is_geographic:
        raise PaftaError("Bu sayılar enlem ve boylam olamaz. Metre cinsinden koordinat için haritanın sistemi de metre olmalı ya da başına UTM dilimini yaz: 36T 486000 4420000")
    return _from(crs, a, b, crs.name)


def _degrees(lat, lon):
    if abs(lat) > 90 or abs(lon) > 180:
        return None
    return lon, lat, f"enlem {lat:.5f}, boylam {lon:.5f}"


def _from(crs, x, y, name):
    try:
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y, errcheck=True)
    except (ProjError, CRSError):
        lon = lat = np.inf
    if not (np.isfinite(lon) and np.isfinite(lat)):
        raise PaftaError(f"Bu koordinat {name} sisteminde geçerli değil.")
    return lon, lat, f"{name}: {x:.2f}, {y:.2f}"


def _dms(text):
    out, free = {}, []
    clean = re.sub(r"\s*[,;]\s+", "  ", text.upper().replace("İ", "I"))
    first = clean[:1] in SIDES                                  # K 39.92 D 32.85
    marks = re.sub(r"([KNGSDEBW])", r" \1", clean) if first else re.sub(r"([KNGSDEBW])", r"\1 ", clean)
    for m in (PREFIX if first else SUFFIX).finditer(marks):
        before, d, mi, s, after = m.groups()
        v = abs(_f(d)) + (_f(mi) if mi else 0) / 60 + (_f(s) if s else 0) / 3600
        sign = -1 if d.startswith("-") else 1
        if (mi and _f(mi) >= 60) or (s and _f(s) >= 60):
            return None
        side = before if first else after
        if side:
            axis, way = SIDES[side]
            out[axis] = v * way * sign
        else:
            free.append(v * sign)
    if not out and len(free) == 2:
        out = {"y": free[0], "x": free[1]}
    return _degrees(out["y"], out["x"]) if set(out) == {"x", "y"} and not (free and len(free) != 2) else None


def in_layers(layers, text, crs, most=30):
    """Açık vektör katmanların yazı ve sayı alanlarında geçen kayıtlar: (başlık, sınırlar). Tam uyanlar önce gelir."""
    want = fold(text.strip())
    if not want:
        return []
    found = []
    for layer in layers:
        if layer.kind != "vector" or layer.online:
            continue
        bounds = layer.geoms(crs)[2]
        for f in layer.fields:
            col = layer.gdf[f]
            if pd.api.types.is_float_dtype(col.dtype) or pd.api.types.is_datetime64_any_dtype(col.dtype) or pd.api.types.is_bool_dtype(col.dtype):
                continue
            values = col.dropna().astype(str)
            if pd.api.types.is_integer_dtype(col.dtype):
                hit = values[values == text.strip()]
            else:
                kinds = {v: fold(v) for v in values.unique()}
                hit = values[values.map(kinds).str.contains(want, regex=False)]
            for i, v in hit.iloc[:most * 4].items():
                if np.isfinite(bounds[i]).all():
                    k = fold(v)
                    found.append((k != want, not k.startswith(want), len(k), f"{v}  ({layer.name}, {f})", tuple(map(float, bounds[i]))))
    found.sort(key=lambda r: r[:4])
    out, seen = [], set()
    for *_, title, box in found:
        if (title, box) not in seen:
            seen.add((title, box))
            out.append((title, box))
    return out[:most]


def around(lon, lat, crs, metres=500):
    """Noktanın çevresi, harita koordinatlarında."""
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat) if crs is not None else (lon, lat)
    if not (np.isfinite(x) and np.isfinite(y)):
        raise PaftaError("Bu yer haritanın koordinat sisteminde gösterilemiyor.")
    from .render import metres_per_unit
    d = metres / metres_per_unit(crs if crs is not None else CRS.from_epsg(4326), y)
    return (x - d, y - d, x + d, y + d), (x, y)


# --- yer imleri ------------------------------------------------------------------
def bookmark(name, extent, crs):
    name = name.strip()
    if not name:
        raise PaftaError("Yer imine bir ad ver.")
    return {"ad": name, "alan": [float(v) for v in extent], "crs": crs.to_wkt() if crs is not None else None}


def clean(marks):
    """Projeden okunan listeyi denetler."""
    out = []
    for m in marks if isinstance(marks, list) else []:
        try:
            box = [float(v) for v in m["alan"]]
            if len(box) == 4 and np.isfinite(box).all() and str(m["ad"]).strip():
                out.append({"ad": str(m["ad"]), "alan": box, "crs": str(m["crs"]) if m.get("crs") else None})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def extent_of(mark, crs):
    """Yer iminin alanı, haritanın şimdiki sisteminde."""
    box = tuple(mark["alan"])
    if mark["crs"] and crs is not None:
        old = CRS.from_wkt(mark["crs"])
        if old != crs:
            box = Transformer.from_crs(old, crs, always_xy=True).transform_bounds(*box)
    if not np.isfinite(box).all():
        raise PaftaError("Yer imi haritanın koordinat sisteminde gösterilemiyor.")
    return box
