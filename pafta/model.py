"""Model: birbirine bağlı araç adımları. JSON olarak saklanır, arayüz olmadan da çalışır.

{"name", "inputs": [{"id", "label", "kind", "value"}],
 "steps": [{"id", "label", "tool", "values": {parametre: sabit | {"from": kimlik, "output": 0} | [gönderme, …]}, "keep"}]}
Metin ve sayı parametrelerinde {girdi adı}, formüllerde [adım ya da girdi adı] kullanılabilir.

Tekrar: girdide "each" varsa ona bağlı adımlar her değer için yeniden çalışır.
  {"by": alan}: katman, alanın her değeri için bölünür (alan boşsa nesne nesne); {"folder": true}: klasördeki her dosya;
  {"list": true}: sayı ya da metin listesi. Birden çok tekrarlı girdide bütün birleşimler çalışır. {girdi adı} o turun adıdır.
  Adımda "after": true ise adım turlar bitince bir kez çalışır; turlardan gelen vektörler birleştirilmiş olarak gelir.
Koşul: adımda "when": {"of": kimlik, "output", "measure", "field", "op", "value"}. Sağlanmazsa adım ve ona bağlı olanlar atlanır;
  "otherwise": gönderme verilirse adımın yerine o geçer."""
import itertools
import json
import keyword
import re
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import core, tools
from .core import Layer, PaftaError

VALUE_KINDS = ("number", "text")
MEASURES = {"count": "nesne sayısı", "sum": "toplam", "mean": "ortalama", "min": "en küçük", "max": "en büyük"}
OPS = {">": lambda a, b: a > b, "≥": lambda a, b: a >= b, "<": lambda a, b: a < b, "≤": lambda a, b: a <= b,
       "=": lambda a, b: a == b, "≠": lambda a, b: a != b}
MAX_TURNS = 100_000
_NAME = re.compile(r"\{([^{}]+)\}")
_RASTER = re.compile(r"\[([^\[\]@]+)(?:@\d+)?\]")


def new(name="Model"):
    return {"name": name, "inputs": [], "steps": []}


def nodes(model):
    return {n["id"]: n for n in [*model["inputs"], *model["steps"]]}


def free_id(model, prefix):
    used, n = nodes(model), 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


def free_label(model, label, skip=None):
    used = {n["label"] for n in nodes(model).values() if n["id"] != skip}
    n, out = 1, label
    while out in used:
        n += 1
        out = f"{label} {n}"
    return out


def refs(model, step):
    """Adımın doğrudan bağlı olduğu düğüm kimlikleri."""
    labels = {n["label"]: k for k, n in nodes(model).items()}
    out, tool = [], tools.get(step["tool"])
    for key, value in step["values"].items():
        if isinstance(value, dict):
            out.append(value["from"])
        elif isinstance(value, list):
            out += [v["from"] for v in value]
        elif isinstance(value, str):
            names = _NAME.findall(value)
            if tool.param(key) and tool.param(key)[2] == "formula":
                names += _RASTER.findall(value)
            out += [labels[n] for n in names if n in labels]
    if when := step.get("when"):
        out += [when["of"], *(labels[n] for n in _NAME.findall(str(when["value"])) if n in labels)]
    if step.get("otherwise"):
        out.append(step["otherwise"]["from"])
    return list(dict.fromkeys(out))


def order(model):
    """Çalışma sırası; döngüde hata verir."""
    steps = {s["id"]: s for s in model["steps"]}
    done, out = {i["id"] for i in model["inputs"]}, []
    while len(out) < len(steps):
        ready = [s for k, s in steps.items() if k not in done and all(r in done for r in refs(model, s))]
        if not ready:
            left = ", ".join(s["label"] for k, s in steps.items() if k not in done)
            raise PaftaError(f"Modelde kendine dönen ya da kopuk bağlantı var: {left}")
        for s in ready:
            done.add(s["id"])
            out.append(s)
    return out


def loops(model):
    """Her düğümün bağlı olduğu tekrarlı girdiler ve turlar bitince çalışan adımlar: ({kimlik: küme}, {kimlik})"""
    on, after = {i["id"]: {i["id"]} if i.get("each") else set() for i in model["inputs"]}, set()
    for s in order(model):
        needs = refs(model, s)
        if s.get("after") or any(r in after for r in needs):
            after.add(s["id"])
            on[s["id"]] = set()
        else:
            on[s["id"]] = set().union(*(on[r] for r in needs)) if needs else set()
    return on, after


def _loop_problems(model):
    on, after = loops(model)
    names = {i["label"]: i for i in model["inputs"]}
    out = []
    for s in model["steps"]:
        if s["id"] not in after:
            continue
        early = [r for r in refs(model, s) if r not in after and on[r]]
        for r in early:
            node = nodes(model)[r]
            if "tool" not in node and node["kind"] in VALUE_KINDS:
                out.append((s["id"], f"{s['label']}: turlar bittikten sonra çalışıyor; “{node['label']}” değeri burada kullanılamaz."))
            elif produces(node) == "raster" and "tool" in node:
                single = [k for k, v in s["values"].items() if isinstance(v, dict) and v["from"] == r]
                if single or s.get("when", {}).get("of") == r or (s.get("otherwise") or {}).get("from") == r:
                    out.append((s["id"], f"{s['label']}: her turdan ayrı bir raster geliyor. Birleştirmek için birden çok raster alan bir araç kullan (ör. mozaik)."))
        texts = [v for v in s["values"].values() if isinstance(v, str)]
        for n in {n for v in texts for n in _NAME.findall(v) if n in names and names[n]["kind"] in tools.LAYERS}:
            out.append((s["id"], f"{s['label']}: turlar bittikten sonra çalışıyor; “{n}” değeri burada kullanılamaz."))
    return out


def problems(model):
    """Çalıştırmadan bulunabilen sorunlar: [(düğüm kimliği, açıklama)]"""
    out, known = [], nodes(model)
    if not model["steps"]:
        return [(None, "Modelde araç yok.")]
    for s in model["steps"]:
        try:
            tool = tools.get(s["tool"])
        except PaftaError as exc:
            out.append((s["id"], str(exc)))
            continue
        for key, label, kind, arg in tool.params:
            v = s["values"].get(key)
            if kind == "rasters":
                if len(v or []) < (1 if s.get("after") else 2):      # her turdan bir raster gelir
                    out.append((s["id"], f"{s['label']}: “{label}” için en az iki raster bağla."))
                for x in v or []:
                    if x["from"] not in known:
                        out.append((s["id"], f"{s['label']}: “{label}” silinmiş bir adıma bağlı."))
                    elif not _compatible(known[x["from"]], "raster", x.get("output", 0)):
                        out.append((s["id"], f"{s['label']}: “{label}” ile {known[x['from']]['label']} uyuşmuyor."))
            elif kind in tools.LAYERS and v is None and not arg:
                out.append((s["id"], f"{s['label']}: “{label}” bağlı değil."))
            elif isinstance(v, dict) and v["from"] not in known:
                out.append((s["id"], f"{s['label']}: “{label}” silinmiş bir adıma bağlı."))
            elif isinstance(v, dict) and not _compatible(known[v["from"]], kind, v.get("output", 0)):
                out.append((s["id"], f"{s['label']}: “{label}” ile {known[v['from']]['label']} uyuşmuyor."))
            elif kind.startswith(("field", "number_field")) and not v and not arg:
                out.append((s["id"], f"{s['label']}: “{label}” boş."))
            elif isinstance(v, str):
                labels = _texts(model)
                bad = [n for n in _NAME.findall(v) if n not in labels]
                if kind == "formula":
                    bad += [n for n in _RASTER.findall(v) if n not in {x["label"] for x in known.values()}]
                    if not _RASTER.search(v):
                        out.append((s["id"], f"{s['label']}: formülde raster adı yok."))
                out += [(s["id"], f"{s['label']}: “{n}” adlı girdi yok.") for n in bad]
        out += [(s["id"], f"{s['label']}: {t}") for t in _when_problems(model, s, known)]
    if not out:
        try:
            out += _loop_problems(model)
        except PaftaError as exc:
            out.append((None, str(exc)))
    return out


def _texts(model):
    """{…} içinde yazılabilecek adlar: değer girdileri ve tekrarlı katmanlar (o turun adı)."""
    return {n["label"] for n in model["inputs"] if n["kind"] in VALUE_KINDS or n.get("each")}


def _when_problems(model, s, known):
    if s.get("otherwise"):
        ref = s["otherwise"]
        if ref["from"] not in known:
            yield "koşul sağlanmazsa kullanılacak katman silinmiş."
        elif produces(known[ref["from"]], ref.get("output", 0)) in VALUE_KINDS or (
                (produces(known[ref["from"]], ref.get("output", 0)) == "raster") != (produces(s) == "raster")):
            yield f"koşul sağlanmazsa yerine geçecek “{known[ref['from']]['label']}” aynı türde değil."
    if not (when := s.get("when")):
        return
    if when["of"] not in known:
        yield "koşulun baktığı katman silinmiş."
        return
    have = produces(known[when["of"]], when.get("output", 0))
    if have == "raster" and when["measure"] in ("count", "sum"):
        yield "raster koşulunda ortalama, en küçük ya da en büyük kullanılabilir."
    elif have not in ("raster", *VALUE_KINDS) and when["measure"] != "count" and not when.get("field"):
        yield "koşul için alan seçilmedi."
    if not str(when["value"]).strip():
        yield "koşulda karşılaştırılacak değer boş."
    for n in _NAME.findall(str(when["value"])):
        if n not in _texts(model):
            yield f"“{n}” adlı girdi yok."


def produces(node, output=0):
    """Düğümün verdiği katman türü. Raster araçlarının ikinci çıktısı vektördür (en ucuz yol)."""
    if "tool" not in node:
        return node["kind"]
    if output:
        return "vector"
    return "raster" if tools.get(node["tool"]).suffix else "vector"


def _compatible(node, kind, output=0):
    have = produces(node, output)
    if kind in tools.LAYERS:
        return have in tools.LAYERS and (have == "raster") == (kind == "raster")
    return have in VALUE_KINDS


# --- tekrar ve koşul --------------------------------------------------------------------------
def split(layer, by=""):
    """Katmanı alanın değerlerine göre böler: [(tur adı, katman)]. Alan boşsa her nesne ayrı turdur."""
    gdf = layer.subset()
    if by:
        field = next((c for c in gdf.columns if str(c) == by), None)
        if field is None:
            raise PaftaError(f"{layer.name} katmanında “{by}” alanı yok. Olanlar: {', '.join(map(str, layer.fields))}")
        values = gdf[field]
        parts = [(_turn_name(v), gdf[(values == v).to_numpy(bool, na_value=False)]) for v in sorted(values.dropna().unique(), key=_key)]
        if values.isna().any():
            parts.append(("boş", gdf[values.isna().to_numpy()]))
    else:
        parts = [(str(n), gdf.iloc[[n - 1]]) for n in range(1, len(gdf) + 1)]
    return [(name, Layer(f"{layer.name} - {name}", part.reset_index(drop=True))) for name, part in parts]


def _key(v):
    return (0, float(v), "") if isinstance(v, (int, float, np.number)) else (1, 0.0, core.fold(str(v)))


def _turn_name(v):
    return f"{v:g}" if isinstance(v, (float, np.floating)) else str(v)


def listed(text, number=True):
    """“5; 10; 20” ya da “0 - 100 : 10” (baştan sona, adımla)."""
    text = str(text).strip()
    if number and (m := re.fullmatch(r"(-?[\d.,]+)\s*(?:-|–)\s*(-?[\d.,]+)\s*:\s*([\d.,]+)", text)):
        a, b, step = (core.to_float(x) for x in m.groups())
        if step <= 0 or (b - a) / step > MAX_TURNS:
            raise PaftaError(f"Adım aralığı anlaşılamadı: {text}")
        return [round(a + n * step, 10) for n in range(int(np.floor((b - a) / step + 1e-9)) + 1)]
    parts = [p.strip() for p in re.split(r"[;\n]", text) if p.strip()]
    if not number:
        return parts
    try:
        return [core.to_float(p) for p in parts]
    except ValueError:
        raise PaftaError(f"Sayı listesi anlaşılamadı: {text}. Örnek: 5; 10; 20 ya da 0 - 100 : 10") from None


def files(folder, kind):
    """Klasörde bu türe uyan dosyalar: [(ad, yol)]"""
    folder = Path(str(folder))
    if not folder.is_dir():
        raise PaftaError(f"Klasör yok: {folder}")
    fits = core.is_raster if kind == "raster" else (lambda p: p.suffix.lower() in core.CLOUD_EXT) if kind == "cloud" else (
        lambda p: p.suffix.lower() in core.VECTOR_EXT and not core.is_raster(p))
    return [(p.stem, p) for p in sorted(folder.iterdir(), key=lambda p: core.fold(p.name)) if not p.name.startswith(".") and fits(p)]


def turns(node, value):
    """Tekrarlı girdinin turları: [(ad, değeri veren işlev)]"""
    each, kind = node["each"], node["kind"]
    if kind in VALUE_KINDS:
        out = [(_turn_name(v), lambda v=v: v) for v in listed(value, kind == "number")]
    elif each.get("folder"):
        def read(path):
            layer = tools.open_any(path)
            if not tools.fits(layer, kind):
                raise PaftaError(f"{path.name} bir {tools.WHAT[kind]} katmanı değil.")
            return layer
        out = [(name, lambda p=p: read(p)) for name, p in files(value, kind)]
    else:
        out = [(name, lambda l=l: l) for name, l in split(value, each.get("by", ""))]
    if not out:
        raise PaftaError(f"“{node['label']}” için tekrarlanacak bir şey bulunamadı.")
    return out


def merge(parts, column="tur"):
    """Turlardan gelen katmanları tek katmanda toplar; `column` hangi turdan geldiğini yazar. parts: [(tur adı, katman)]"""
    first = parts[0][1]
    frames, base = [], next((l.gdf.crs for _, l in parts if l.gdf.crs is not None), None)
    while column in {str(c) for _, l in parts for c in l.gdf.columns}:
        column += "_tur"
    for name, layer in parts:
        gdf = layer.gdf if base is None or layer.gdf.crs is None or layer.gdf.crs == base else layer.gdf.to_crs(base)
        gdf = gdf if gdf.geometry.name == "geometry" else gdf.rename_geometry("geometry")
        frames.append(gdf.assign(**{column: name}))
    full = [f for f in frames if len(f)] or frames[:1]
    out = gpd.GeoDataFrame(pd.concat(full, ignore_index=True), geometry="geometry", crs=base)
    out = out[[c for c in out.columns if c != "geometry"] + ["geometry"]]
    new_layer = Layer(first.name, out)
    if first.cat_field:
        new_layer.cat_field, new_layer.cats = first.cat_field, [[v, c] for v, c in dict(c for _, l in parts for c in map(tuple, l.cats)).items()]
    return new_layer


def measure(thing, what="count", field=None):
    """Koşulda karşılaştırılan ölçü: nesne sayısı, alanın ya da rasterin özeti; sayı ve metinde kendisi."""
    if not isinstance(thing, Layer):
        return thing
    if thing.raster:
        from . import raster
        lo, hi, total, n = np.inf, -np.inf, 0.0, 0
        with raster._open(thing) as src:
            for w, _, _ in raster._windows(src.width, src.height):
                a = raster._read(src, window=w)
                a = a[np.isfinite(a)]
                if len(a):
                    lo, hi, total, n = min(lo, a.min()), max(hi, a.max()), total + a.sum(), n + len(a)
        return np.nan if not n else {"min": lo, "max": hi, "mean": total / n}[what]
    gdf = thing.subset()
    if what == "count":
        return len(gdf)
    name = next((c for c in gdf.columns if str(c) == str(field)), None)
    if name is None:
        raise PaftaError(f"Koşul: {thing.name} katmanında “{field}” alanı yok.")
    return float(getattr(pd.to_numeric(gdf[name], errors="coerce"), what)()) if len(gdf) else np.nan


def holds(have, op, value):
    """Sayılar sayı olarak, kalanı metin olarak karşılaştırılır."""
    try:
        a, b = (x if isinstance(x, (int, float, np.number)) else core.to_float(str(x)) for x in (have, value))
    except ValueError:
        a, b = core.fold(str(have)), core.fold(str(value))
    return False if a != a else bool(OPS[op](a, b))


class _Runner:
    def __init__(self, model, folder, tmp, report):
        self.model, self.folder, self.tmp, self.report = model, folder, tmp, report
        self.known, self.steps = nodes(model), order(model)
        self.on, self.after = loops(model)
        used = {r for s in self.steps for r in refs(model, s)}
        self.kept = {s["id"] for s in self.steps if s.get("keep") or s["id"] not in used}
        self.have, self.texts, self.notes = {}, {}, []
        self.done = 0

    def fetch(self, ref, step):
        """Bağlı sonuç; adım atlanmışsa None."""
        results, at = self.have[ref["from"]], ref.get("output", 0)
        if results is None:
            return None
        if at >= len(results):
            raise PaftaError(f"{step['label']}: {self.known[ref['from']]['label']} adımının {at + 1}. çıktısı yok.")
        return results[at]

    def say(self, text):
        return _NAME.sub(lambda m: str(self.texts[m[1]]), text)

    def one(self, s, where):
        """Adımı çalıştırır; atlanırsa None."""
        tool, label = tools.get(s["tool"]), s["label"]
        if when := s.get("when"):
            thing = self.fetch({"from": when["of"], "output": when.get("output", 0)}, s)
            have = None if thing is None else measure(thing, when["measure"], when.get("field"))
            if thing is None or not holds(have, when["op"], self.say(str(when["value"]))):
                shown = "yok" if thing is None else core.fmt(have, 4) if isinstance(have, (float, np.floating)) else str(have)
                self.notes.append((where, label, "atlandı", f"koşul sağlanmadı: {shown} {when['op']} {self.say(str(when['value']))}"))
                other = self.fetch(s["otherwise"], s) if s.get("otherwise") else None
                return None if other is None else [other]
        values, rasters = {}, []
        for key, v in s["values"].items():
            kind = tool.param(key)[2]
            if isinstance(v, dict):
                v = self.fetch(v, s)
                if v is None and not tool.param(key)[3]:
                    return None
            elif isinstance(v, list):
                v = [x for ref in v for x in self._many(ref, s)]
                if len(v) < 2:
                    return None
            elif isinstance(v, str):
                v = self.say(v)
                if kind == "formula":
                    for name in dict.fromkeys(_RASTER.findall(v)):
                        got = self.have[next(k for k, x in self.known.items() if x["label"] == name)]
                        if got is None:
                            return None
                        rasters.append(_named(got[0], name))
            values[key] = v
        name = f"{label} - {where}" if where else label
        path = tools.free_path(self.folder if s["id"] in self.kept else self.tmp, name) if tool.suffix else None
        return tools.execute(s["tool"], values, path, name, rasters)

    def _many(self, ref, step):
        """Raster listesi parametresi; turlar bittiyse her turun rasteri."""
        got = self.have[ref["from"]]
        if isinstance(got, _Turns):
            return [r[ref.get("output", 0)] for _, r in got.rows]
        got = self.fetch(ref, step)
        return [] if got is None else [got]

    def go(self, inputs):
        looped, total = [], 0
        for i in self.model["inputs"]:
            v = inputs.get(i["id"], i.get("value"))
            if i.get("each"):
                looped.append((i, turns(i, v)))
                self.have[i["id"]] = [v] if isinstance(v, Layer) else None
                continue
            if i["kind"] in tools.LAYERS and not isinstance(v, Layer):
                raise PaftaError(f"“{i['label']}” girdisi için katman seçilmedi.")
            self.have[i["id"]] = [v]
            if i["kind"] in VALUE_KINDS:
                self.texts[i["label"]] = v
        whole = dict(self.have)
        once = [s for s in self.steps if not self.on[s["id"]] and s["id"] not in self.after]
        inside = [s for s in self.steps if self.on[s["id"]]]
        last = [s for s in self.steps if s["id"] in self.after]
        combos = int(np.prod([len(t) for _, t in looped])) if looped and inside else 0
        if combos > MAX_TURNS:
            raise PaftaError(f"Model {combos} tur çalışacaktı; en çok {MAX_TURNS} olabilir.")
        total = len(once) + combos * len(inside) + len(last)
        out = {}
        for s in once:
            out[s["id"]] = self._step(s, "", total)
        if combos:
            out |= self._turns(looped, inside, combos, total)
            self.have |= {i["id"]: whole[i["id"]] for i, _ in looped}
        for s in last:
            out[s["id"]] = self._step(s, "", total)
        layers = []
        for s in self.steps:
            got = out.get(s["id"])
            if s["id"] in self.kept and got:
                layers += got
        return layers + self._summary(combos)

    def _step(self, s, where, total):
        self.done += 1
        self.report(min(self.done, total), total, f"{where}: {s['label']}" if where else s["label"])
        try:
            self.have[s["id"]] = self.one(s, where)
        except PaftaError as exc:
            raise PaftaError(f"“{s['label']}” adımında durdu:\n{exc}") from exc
        return self.have[s["id"]]

    def _turns(self, looped, inside, combos, total):
        """Bütün turlar. Bir turun hatası diğerlerini durdurmaz; yalnızca bağlı olduğu girdi değişen adım yeniden çalışır."""
        rows, last_key, errors = {s["id"]: [] for s in inside}, {}, []
        order_ = [i["id"] for i, _ in looped]
        for turn, combo in enumerate(itertools.product(*(range(len(t)) for _, t in looped))):
            now = dict(zip(order_, combo))
            names = {i["id"]: t[now[i["id"]]][0] for i, t in looped}
            broken = None
            try:
                for i, t in looped:
                    if last_key.get(i["id"]) != now[i["id"]]:
                        last_key[i["id"]] = None
                        self.have[i["id"]] = [t[now[i["id"]]][1]()]
                        last_key[i["id"]] = now[i["id"]]
                    self.texts[i["label"]] = names[i["id"]] if i["kind"] in tools.LAYERS or i["kind"] == "text" else self.have[i["id"]][0]
            except PaftaError as exc:
                broken = str(exc)
            self.done = total - (combos - turn) * len(inside) - sum(s["id"] in self.after for s in self.steps)
            for s in inside:
                key = tuple(now[k] for k in order_ if k in self.on[s["id"]])
                where = ", ".join(names[k] for k in order_ if k in self.on[s["id"]])
                if broken is not None:
                    break
                if last_key.get(s["id"]) == key:
                    self.done += 1
                    continue
                last_key[s["id"]] = None
                try:
                    got = self._step(s, where, total)
                except PaftaError as exc:
                    broken = str(exc)
                    break
                last_key[s["id"]] = key
                if got is not None:
                    rows[s["id"]].append((where, got))
            if broken is not None:
                errors.append(broken)
                self.notes.append((", ".join(names.values()), "", "hata", broken.replace("\n", " ")))
        if len(errors) == combos:
            raise PaftaError(f"Turların hiçbiri tamamlanamadı. İlk hata:\n{errors[0]}")
        out = {}
        for s in inside:
            got = rows[s["id"]]
            column = ", ".join(self.known[k]["label"] for k in order_ if k in self.on[s["id"]])
            if not got:
                self.have[s["id"]] = out[s["id"]] = None
            elif produces(s) == "raster":
                self.have[s["id"]], out[s["id"]] = _Turns(got), [l for _, r in got for l in r]
            else:
                self.have[s["id"]] = out[s["id"]] = [merge([(w, r[n]) for w, r in got if n < len(r)], column) for n in range(max(len(r) for _, r in got))]
                for n, l in enumerate(out[s["id"]]):
                    l.name = s["label"] if not n else f"{s['label']} {n + 1}"
        return out

    def _summary(self, combos):
        if not combos and not self.notes:
            return []
        failed = sum(state == "hata" for _, _, state, _ in self.notes)
        frame = pd.DataFrame([("", "", "özet", f"{combos - failed} tur tamamlandı, {failed} turda hata") if combos else ("", "", "özet", "koşullar"), *self.notes],
                             columns=["tur", "adım", "durum", "açıklama"])
        return [Layer(f"{self.model['name']} - çalışma özeti", gpd.GeoDataFrame(frame, geometry=[None] * len(frame)))]


class _Turns:
    """Turlardan gelen rasterler: [(tur adı, [katman])]"""

    def __init__(self, rows):
        self.rows = rows


def run(model, inputs, folder, report=lambda n, total, text: None):
    """Modeli çalıştırır. `inputs`: {girdi kimliği: katman ya da değer}; klasör tekrarında klasör yolu, liste tekrarında metin.

    İşaretli ve son adımların sonuçlarını döndürür; tekrar ya da koşul varsa sonuna özet tablosu eklenir. Ara rasterler silinir."""
    bad = problems(model)
    if bad:
        raise PaftaError("Model çalıştırılamaz:\n" + "\n".join(t for _, t in bad))
    with tempfile.TemporaryDirectory(prefix="pafta_model_", ignore_cleanup_errors=True) as tmp:
        return _Runner(model, folder, tmp, report).go(inputs)


def _named(layer, name):
    import copy
    new_layer = copy.copy(layer)
    new_layer.name = name
    return new_layer


def save(model, path):
    Path(path).write_text(json.dumps({"pafta_model": 1, **model}, ensure_ascii=False, indent=1), encoding="utf-8")


def load(path):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        assert body.pop("pafta_model") == 1
        return validated(body)
    except (OSError, ValueError, KeyError, AssertionError, TypeError, AttributeError) as exc:
        raise PaftaError(f"Model dosyası okunamadı: {Path(path).name}") from exc


def _each(i):
    each = i["each"]
    if i["kind"] in VALUE_KINDS:
        return {"list": True}
    return {"folder": True} if each.get("folder") or i["kind"] in ("raster", "cloud") else {"by": str(each.get("by") or "")}


def _when(w):
    if w["measure"] not in MEASURES or w["op"] not in OPS:
        raise ValueError(w["measure"], w["op"])
    return {"of": str(w["of"]), "output": int(w.get("output", 0)), "measure": w["measure"], "field": str(w.get("field") or ""),
            "op": w["op"], "value": str(w["value"])}


def validated(body):
    """Dosyadan gelen yapının biçimini denetler."""
    model = {"name": str(body["name"]), "inputs": [], "steps": []}
    for i in body["inputs"]:
        if i["kind"] not in (*tools.LAYERS, *VALUE_KINDS):
            raise ValueError(i["kind"])
        model["inputs"].append({"id": str(i["id"]), "label": str(i["label"]), "kind": i["kind"], "value": i.get("value"),
                                **({"each": _each(i)} if i.get("each") else {}), **{k: float(i[k]) for k in ("x", "y") if k in i}})
    for s in body["steps"]:
        def ref(v):
            return {"from": str(v["from"]), "output": int(v.get("output", 0))}
        values = {str(k): ref(v) if isinstance(v, dict) else [ref(x) for x in v] if isinstance(v, list) else v
                  for k, v in s["values"].items()}
        model["steps"].append({"id": str(s["id"]), "label": str(s["label"]), "tool": str(s["tool"]), "values": values,
                               "keep": bool(s.get("keep")), **({"after": True} if s.get("after") else {}),
                               **({"when": _when(s["when"])} if s.get("when") else {}), **({"otherwise": ref(s["otherwise"])} if s.get("otherwise") else {}), **{k: float(s[k]) for k in ("x", "y") if k in s}})
    ids = [n["id"] for n in [*model["inputs"], *model["steps"]]]
    if len(set(ids)) != len(ids):
        raise ValueError("yinelenen kimlik")
    return model


def to_python(model):
    """Aynı işi yapan Python betiği."""
    names, lines = {}, [f"# {model['name']}: Pafta modelinden üretildi", ""]
    on, after = loops(model)
    known = nodes(model)

    def var(label):
        text = re.sub(r"\W+", "_", label.lower()).strip("_") or "x"
        text = f"_{text}" if text[0].isdigit() or keyword.iskeyword(text) or text == "pafta" else text
        n, out = 1, text
        while out in names.values():
            n += 1
            out = f"{text}_{n}"
        return out
    texts, looped = {}, [i for i in model["inputs"] if i.get("each")]
    for i in model["inputs"]:
        names[i["id"]] = v = var(i["label"])
        layer = i["kind"] in tools.LAYERS
        if i.get("each"):
            names[i["id"] + ":all"], names[i["id"] + ":name"] = var(v + "_hepsi"), var(v + "_adı")
            texts[i["label"]] = names[i["id"] + ":name"] if layer else v
        elif not layer:
            texts[i["label"]] = v
        if layer and (i.get("each") or {}).get("folder"):
            lines.append(f"{names[i['id'] + ':all']} = pafta.dosyalar('C:/veri', {i['kind']!r})  # klasörün yolunu yaz")
        elif i.get("each"):
            lines.append(f"{names[i['id'] + ':all']} = " + (f"pafta.turlar(pafta.katman({i['label']!r}), {i['each'].get('by') or None!r})  # haritadaki katmanın adını yaz"
                                                             if layer else f"pafta.liste({str(i.get('value') or '')!r}, {i['kind'] == 'number'})"))
        else:
            lines.append(f"{v} = pafta.katman({i['label']!r})  # haritadaki katmanın adını yaz" if layer else f"{v} = {i.get('value')!r}")
    steps = order(model)
    used = {r for s in steps for r in refs(model, s)}
    kept = {s["id"] for s in steps if s.get("keep") or s["id"] not in used}
    labels = {n["label"]: k for k, n in known.items()}
    maybe = set()       # atlanabilen adımlar: değeri None olabilir

    def text_of(v):
        if not isinstance(v, str) or not _NAME.search(v):
            return repr(v)
        whole = _NAME.fullmatch(v)
        return texts[whole[1]] if whole else " + ".join(f"str({texts[p]})" if n % 2 else repr(p) for n, p in enumerate(_NAME.split(v)) if p)

    def ref(x):
        return names[x["from"]] + (f"[{x['output']}]" if x.get("output") else "")

    def emit(s, pad):
        tool, args, needs = tools.get(s["tool"]), [], []
        for key, v in s["values"].items():
            if isinstance(v, dict):
                text = ref(v)
                if v["from"] in maybe:
                    if tool.param(key)[3]:
                        text = f"{text} if {names[v['from']]} is not None else None"
                    else:
                        needs.append(v["from"])
            elif isinstance(v, list):
                parts = []
                for x in v:
                    turns_ = s["id"] in after and x["from"] not in after and on[x["from"]]
                    parts.append(f"*{names[x['from'] + ':each']}.values()" if turns_ else
                                 f"*([{ref(x)}] if {names[x['from']]} is not None else [])" if x["from"] in maybe else ref(x))
                text = f"[{', '.join(parts)}]"
            else:
                text = text_of(v)
            args.append(f"{key}={text}")
            if tool.param(key)[2] == "formula":
                found = list(dict.fromkeys(_RASTER.findall(v)))
                args.append(f"rasterler={{{', '.join(f'{n!r}: {names[labels[n]]}' for n in found)}}}")
                needs += [labels[n] for n in found if labels[n] in maybe]
        name = names[s["id"]] = var(s["label"])
        call = f"pafta.calistir({s['tool']!r}, {', '.join(args)})"
        tests = []
        if when := s.get("when"):
            if when["of"] in maybe:
                needs.append(when["of"])
            tests.append(f"pafta.kosul({ref({'from': when['of'], 'output': when.get('output', 0)})}, {when['measure']!r}, {when['op']!r}, "
                         f"{text_of(when['value'])}" + (f", {when['field']!r})" if when.get("field") else ")"))
        tests = [f"{names[n]} is not None" for n in dict.fromkeys(needs)] + tests
        if tests:
            other = s.get("otherwise") if when else None
            lines.append(f"{pad}{name} = {ref(other) if other else None}")
            lines.append(f"{pad}if {' and '.join(tests)}:")
            lines.append(f"{pad}    {name} = {call}")
            if not other or needs or other["from"] in maybe:
                maybe.add(s["id"])
        else:
            lines.append(f"{pad}{name} = {call}")

    def show(s):
        if s["id"] in kept:
            lines.append((f"if {names[s['id']]} is not None:\n    " if s["id"] in maybe else "") + f"pafta.ekle({names[s['id']]}, {s['label']!r})")
    for s in steps:
        if not on[s["id"]] and s["id"] not in after:
            emit(s, "")
            show(s)
    inside = [s for s in steps if on[s["id"]]]
    if inside:
        lines.append("")
        for s in inside:
            names[s["id"] + ":each"] = var(var(s["label"]) + "_turları")
            lines.append(f"{names[s['id'] + ':each']} = {{}}")
        for depth, i in enumerate(looped):
            pad = "    " * depth
            all_, name, v = names[i["id"] + ":all"], names[i["id"] + ":name"], names[i["id"]]
            lines.append(f"{pad}for {name}, {v} in {all_}:" if i["kind"] in tools.LAYERS else f"{pad}for {v} in {all_}:")
            seen = {x["id"] for x in looped[:depth + 1]}
            for s in inside:
                if on[s["id"]] <= seen and i["id"] in on[s["id"]]:
                    emit(s, pad + "    ")
                    key = [texts[x["label"]] for x in looped if x["id"] in on[s["id"]]]
                    lines.append(f"{pad}    {names[s['id'] + ':each']}[{', '.join(key)}] = {names[s['id']]}")
        lines.append("")
        for s in inside:
            each, column = names[s["id"] + ":each"], ", ".join(i["label"] for i in looped if i["id"] in on[s["id"]])
            lines.append(f"{each} = {{ad: k for ad, k in {each}.items() if k is not None}}")
            if produces(s) == "raster":
                if s["id"] in kept:
                    lines += [f"for ad, k in {each}.items():", f"    pafta.ekle(k, {s['label'] + ' - '!r} + str(ad))"]
            else:
                lines.append(f"{names[s['id']]} = pafta.birlestir({each}, {column!r})")
                maybe.add(s["id"])
                show(s)
        for i in looped:
            if i["kind"] in tools.LAYERS and not i["each"].get("folder") and any(i["id"] in refs(model, s) for s in steps if s["id"] in after):
                lines.append(f"{names[i['id']]} = pafta.katman({i['label']!r})")
    for s in steps:
        if s["id"] in after:
            emit(s, "")
            show(s)
    return "\n".join(lines) + "\n"


def from_history(entries, name="Geçmişten model"):
    """İşlem geçmişinden model kurar; bir işlemin çıktısını kullanan sonraki işlem ona bağlanır."""
    model, made = new(name), {}
    for e in entries:
        values, tool = {}, tools.get(e["tool"])
        def link(name, kind):
            if name not in made:
                made[name] = {"from": free_id(model, "girdi"), "output": 0}
                model["inputs"].append({"id": made[name]["from"], "label": free_label(model, name), "kind": kind, "value": None})
            return dict(made[name])
        for key, v in e["values"].items():
            if isinstance(v, dict) and "layer" in v:
                values[key] = link(v["layer"], tool.param(key)[2])
            elif isinstance(v, list):
                values[key] = [link(x["layer"], "raster") for x in v]
            else:
                values[key] = v
        sid = free_id(model, "adim")
        for layer in e.get("rasters", []):
            link(layer, "raster")
            label = nodes(model)[made[layer]["from"]]["label"]
            for key, v in values.items():
                if tool.param(key)[2] == "formula":
                    values[key] = re.sub(r"\[" + re.escape(layer) + r"(@\d+)?\]", lambda m, t=label: f"[{t}{m[1] or ''}]", v)
        model["steps"].append({"id": sid, "label": free_label(model, tool.title), "tool": e["tool"], "values": values, "keep": True})
        for n, out in enumerate(e.get("outputs", [])):
            made[out] = {"from": sid, "output": n}
    return model
