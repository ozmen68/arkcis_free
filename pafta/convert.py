"""Veri dönüştürme: alan eşleme, var olan katmana ekleme ve toplu biçim dönüşümü."""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import core, edit
from .core import PaftaError

TYPES = ("metin", "tam sayı", "ondalık", "tarih", "evet/hayır")
YES, NO = {"evet", "true", "1", "e", "doğru", "var"}, {"hayır", "false", "0", "h", "yanlış", "yok"}


def type_of(s):
    t = pd.api.types
    if t.is_bool_dtype(s.dtype):
        return "evet/hayır"
    if t.is_integer_dtype(s.dtype):
        return "tam sayı"
    if t.is_float_dtype(s.dtype):
        return "ondalık"
    return "tarih" if t.is_datetime64_any_dtype(s.dtype) else "metin"


def cast(s, kind):
    """(dönüşmüş sütun, dönüşemeyen dolu değer sayısı)"""
    s = pd.Series(s).reset_index(drop=True)
    blank = s.isna() | (s.astype("string").str.strip() == "").fillna(True)
    if kind == "metin":
        if pd.api.types.is_float_dtype(s.dtype) and (s.dropna() % 1 == 0).all():
            s = s.astype("Int64")
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            s = s.dt.strftime("%d.%m.%Y" if (s.dropna().dt.normalize() == s.dropna()).all() else "%d.%m.%Y %H:%M")
        elif pd.api.types.is_bool_dtype(s.dtype):
            s = s.map({True: "Evet", False: "Hayır"})
        out = s.astype("string").astype(object).where(s.notna(), None)
        return out, 0
    if kind in ("tam sayı", "ondalık"):
        def number(v):
            try:
                return float(v) if not isinstance(v, str) else core.to_float(v)
            except (ValueError, TypeError, PaftaError):
                return np.nan
        v = s.where(~blank).map(number, na_action="ignore").astype("float64") if not pd.api.types.is_numeric_dtype(s.dtype) else pd.to_numeric(s).astype("Float64").to_numpy("float64", na_value=np.nan)
        v = pd.Series(v).where(np.isfinite(v))
        if kind == "tam sayı":
            v = v.where(v % 1 == 0).astype("Int64")
        return v, int((v.isna() & ~blank).sum())
    if kind == "tarih":
        from . import timestat
        try:
            v = timestat.times(s.where(~blank)).astype("datetime64[ms]") if (~blank).any() else pd.Series(pd.NaT, index=s.index, dtype="datetime64[ms]")
        except PaftaError:
            v = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ms]")
        return v, int((v.isna() & ~blank).sum())
    low = s.astype("string").str.strip().map(lambda t: str(t).replace("I", "ı").replace("İ", "i").lower(), na_action="ignore")
    v = low.map(lambda t: True if t in YES | {"1.0"} else False if t in NO | {"0.0"} else None, na_action="ignore").astype("boolean")
    return v, int((v.isna() & ~blank).sum())


def _plain(name):
    text = str(name).replace("I", "ı").replace("İ", "i").lower().translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))
    return "".join(c for c in text if c.isalnum())


def match(source, target=None):
    """Önerilen eşleme: (hedef alan, tür, kaynak ifade). Adlar Türkçe harf ve boşluk farkına bakılmadan eşlenir."""
    if target is None:
        return [(str(f), type_of(source.gdf[f]), f"[{f}]") for f in source.fields]
    own = {_plain(f): f for f in source.fields}
    return [(str(f), type_of(target.gdf[f]), f"[{own[_plain(f)]}]" if _plain(f) in own else "") for f in target.fields]


def build(source, rows, crs=None):
    """Eşlemeyi uygular: (tablo, uyarılar)"""
    names = [r[0].strip() for r in rows]
    if not all(names) or len({n.lower() for n in names}) < len(names):
        raise PaftaError("Hedef alan adları dolu ve birbirinden farklı olmalı.")
    if any(n.lower() in ("geometry", "geom") for n in names):
        raise PaftaError("“geometry” ve “geom” alan adı olarak kullanılamaz.")
    g, out, notes = source.subset().reset_index(drop=True), {}, []
    for name, kind, text in rows:
        text = text.strip()
        if not text:
            values, bad = cast(pd.Series([None] * len(g), dtype=object), kind)
        else:
            whole = text[1:-1] if text.startswith("[") and text.endswith("]") and text.count("[") == 1 else None
            values = g[whole] if whole in g.columns else edit.evaluate(g, text)
            values, bad = cast(values if isinstance(values, pd.Series) else pd.Series([values] * len(g)), kind)
        if bad:
            notes.append(f"{name.strip()}: {bad} değer “{kind}” türüne çevrilemedi, boş bırakıldı")
        out[name.strip()] = values.to_numpy() if kind == "metin" else values
    geo = g.geometry
    if crs is not None and geo.crs is not None and geo.crs != crs:
        geo = geo.to_crs(crs)
    return gpd.GeoDataFrame(out, geometry=geo.to_numpy(object), crs=geo.crs, index=g.index), notes


def append(target, source, rows):
    """Kaynağın (seçim varsa seçili) kayıtlarını hedefe ekler; tek adımda geri alınır. (sayı, uyarılar)"""
    if target.gdf is None or source.gdf is None:
        raise PaftaError("Ekleme vektör katmanlar arasında yapılır.")
    if [r[0] for r in rows] != [str(f) for f in target.fields]:
        raise PaftaError("Hedef alanlar değişmiş. Pencereyi yeniden aç.")
    if target.kind == "vector" and source.kind == "vector":
        if (target.crs is None) != (source.crs is None):
            raise PaftaError("Katmanlardan birinin koordinat sistemi tanımsız.")
        a, b = target.geometry_name(), source.geometry_name()
        if a != b and "Karışık" not in (a,):
            raise PaftaError(f"Geometri türleri farklı: {target.name} {a.lower()}, {source.name} {b.lower()}.")
    new, notes = build(source, rows, target.crs)
    if not len(new):
        raise PaftaError("Eklenecek kayıt yok.")
    old = target.gdf
    if old.geometry.name != "geometry":
        new = new.rename_geometry(old.geometry.name)
    for f in target.fields:
        try:
            new[f] = new[f].astype(old[f].dtype)
        except (TypeError, ValueError):     # boş değer taşıyamayan tür
            pass
    joined = pd.concat([old, new[list(old.columns)]], ignore_index=True)
    joined = gpd.GeoDataFrame(joined, geometry=old.geometry.name, crs=old.crs)
    n = len(old)
    target.edit(joined, np.arange(len(joined)) >= n, np.r_[np.arange(n), np.full(len(new), -1)])
    return len(new), notes


def convert_files(files, folder, ext, epsg=None, single=None, report=lambda *_: None):
    """Dosyalardaki bütün vektör katmanları dönüştürür. single: hepsinin yazılacağı .gpkg/.gdb adı.

    (yazılanlar, atlananlar). Var olan dosyanın üzerine yazılmaz."""
    folder = Path(folder)
    if not folder.is_dir():
        raise PaftaError(f"Klasör yok: {folder}")
    if ext not in core.EXPORT_DRIVERS:
        raise PaftaError(f"Desteklenmeyen biçim: {ext}")
    crs = core.parse_crs(epsg) if epsg else None
    one = folder / (single + ext) if single and ext in (".gpkg", ".gdb") else None
    if one is not None and one.exists():
        raise PaftaError(f"{one.name} zaten var. Başka bir ad seç.")
    done, skipped, used = [], [], set()
    for n, f in enumerate(files, 1):
        f = Path(f)
        try:
            subs = core.list_sublayers(f)
        except PaftaError as exc:
            skipped.append(f"{f.name}: {exc}")
            continue
        for sub, _ in subs:
            label = f.stem if len(subs) == 1 else f"{f.stem}_{sub}"
            report(n, len(files), label)
            try:
                layer = core.open_vector(f, sub if len(subs) > 1 or f.suffix.lower() in (".gdb", ".gpkg") else None)
                g = layer.gdf
                if not len(g):
                    raise PaftaError("kayıt yok")
                if crs is not None and layer.kind == "vector":
                    if g.crs is None:
                        raise PaftaError("koordinat sistemi tanımsız olduğu için dönüştürülemedi")
                    g = g.to_crs(crs)
                name, k = label, 2
                while name.lower() in used or one is None and (folder / (name + ext)).exists():
                    name, k = f"{label}_{k}", k + 1
                path = one or folder / (name + ext)
                core.export(g, path, name if ext in (".gpkg", ".gdb") else None, layer.geom_type)
                used.add(name.lower())
                done.append((str(path), name, len(g)))
            except PaftaError as exc:
                skipped.append(f"{label}: {exc}")
    return done, skipped
