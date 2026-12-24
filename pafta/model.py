"""Model: birbirine bağlı araç adımları. JSON olarak saklanır, arayüz olmadan da çalışır.

{"name", "inputs": [{"id", "label", "kind", "value"}],
 "steps": [{"id", "label", "tool", "values": {parametre: sabit | {"from": kimlik, "output": 0} | [gönderme, …]}, "keep"}]}
Metin ve sayı parametrelerinde {girdi adı}, formüllerde [adım ya da girdi adı] kullanılabilir."""
import json
import re
import tempfile
from pathlib import Path

from . import tools
from .core import Layer, PaftaError

VALUE_KINDS = ("number", "text")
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
    return list(dict.fromkeys(out))


def order(model):
    """Çalışma sırası; döngüde hata verir."""
    steps = {s["id"]: s for s in model["steps"]}
    done, out = {i["id"] for i in model["inputs"]}, []
    while len(out) < len(steps):
        ready = [s for k, s in steps.items() if k not in done and all(r in done for r in refs(model, s))]
        if not ready:
            left = ", ".join(s["label"] for k, s in steps.items() if k not in done)
            raise PaftaError(f"Modelde döngü ya da kopuk bağlantı var: {left}")
        for s in ready:
            done.add(s["id"])
            out.append(s)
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
                if len(v or []) < 2:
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
                labels = {n["label"] for n in model["inputs"] if n["kind"] in VALUE_KINDS}
                bad = [n for n in _NAME.findall(v) if n not in labels]
                if kind == "formula":
                    bad += [n for n in _RASTER.findall(v) if n not in {x["label"] for x in known.values()}]
                    if not _RASTER.search(v):
                        out.append((s["id"], f"{s['label']}: formülde raster adı yok."))
                out += [(s["id"], f"{s['label']}: “{n}” adlı girdi yok.") for n in bad]
    if not out:
        try:
            order(model)
        except PaftaError as exc:
            out.append((None, str(exc)))
    return out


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


def run(model, inputs, folder, report=lambda n, total, text: None):
    """Modeli çalıştırır. `inputs`: {girdi kimliği: katman ya da değer}. İşaretli adımların sonuçlarını döndürür.

    Ara rasterler geçici klasörde tutulur ve sonunda silinir."""
    bad = problems(model)
    if bad:
        raise PaftaError("Model çalıştırılamaz:\n" + "\n".join(t for _, t in bad))
    have, known, out = {}, nodes(model), []
    for i in model["inputs"]:
        v = inputs.get(i["id"], i.get("value"))
        if i["kind"] in tools.LAYERS and not isinstance(v, Layer):
            raise PaftaError(f"“{i['label']}” girdisi için katman seçilmedi.")
        have[i["id"]] = [v]
    texts = {i["label"]: have[i["id"]][0] for i in model["inputs"] if i["kind"] in VALUE_KINDS}
    steps = order(model)
    last = {s["id"] for s in steps} - {r for s in steps for r in refs(model, s)}
    with tempfile.TemporaryDirectory(prefix="pafta_model_", ignore_cleanup_errors=True) as tmp:
        for n, s in enumerate(steps, 1):
            report(n, len(steps), s["label"])
            tool, values, rasters = tools.get(s["tool"]), {}, []
            def fetch(ref, step=s):
                results, at = have[ref["from"]], ref.get("output", 0)
                if at >= len(results):
                    raise PaftaError(f"{step['label']}: {known[ref['from']]['label']} adımının {at + 1}. çıktısı yok.")
                return results[at]
            for key, v in s["values"].items():
                if isinstance(v, (dict, list)):
                    v = fetch(v) if isinstance(v, dict) else [fetch(x) for x in v]
                elif isinstance(v, str):
                    v = _NAME.sub(lambda m: str(texts[m[1]]), v)
                    if tool.param(key)[2] == "formula":
                        for label in dict.fromkeys(_RASTER.findall(v)):
                            node = next(k for k, x in known.items() if x["label"] == label)
                            rasters.append(_named(have[node][0], label))
                values[key] = v
            keep = s.get("keep") or s["id"] in last
            try:
                path = tools.free_path(folder if keep else tmp, s["label"]) if tool.suffix else None
                have[s["id"]] = tools.execute(s["tool"], values, path, s["label"], rasters)
            except PaftaError as exc:
                raise PaftaError(f"“{s['label']}” adımında durdu:\n{exc}") from exc
            if keep:
                out += have[s["id"]]
    return out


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


def validated(body):
    """Dosyadan gelen yapının biçimini denetler."""
    model = {"name": str(body["name"]), "inputs": [], "steps": []}
    for i in body["inputs"]:
        if i["kind"] not in (*tools.LAYERS, *VALUE_KINDS):
            raise ValueError(i["kind"])
        model["inputs"].append({"id": str(i["id"]), "label": str(i["label"]), "kind": i["kind"], "value": i.get("value"),
                                **{k: float(i[k]) for k in ("x", "y") if k in i}})
    for s in body["steps"]:
        def ref(v):
            return {"from": str(v["from"]), "output": int(v.get("output", 0))}
        values = {str(k): ref(v) if isinstance(v, dict) else [ref(x) for x in v] if isinstance(v, list) else v
                  for k, v in s["values"].items()}
        model["steps"].append({"id": str(s["id"]), "label": str(s["label"]), "tool": str(s["tool"]), "values": values,
                               "keep": bool(s.get("keep")), **{k: float(s[k]) for k in ("x", "y") if k in s}})
    ids = [n["id"] for n in [*model["inputs"], *model["steps"]]]
    if len(set(ids)) != len(ids):
        raise ValueError("yinelenen kimlik")
    return model


def to_python(model):
    """Aynı işi yapan Python betiği."""
    names, lines = {}, [f"# {model['name']}: Pafta modelinden üretildi", ""]

    def var(label):
        text = re.sub(r"\W+", "_", label.lower()).strip("_") or "x"
        text = f"_{text}" if text[0].isdigit() or text in ("pafta", "for", "in", "is", "or", "and", "not", "if") else text
        n, out = 1, text
        while out in names.values():
            n += 1
            out = f"{text}_{n}"
        return out
    texts = {}
    for i in model["inputs"]:
        names[i["id"]] = var(i["label"])
        if i["kind"] in tools.LAYERS:
            lines.append(f"{names[i['id']]} = pafta.katman({i['label']!r})  # haritadaki katmanın adını yaz")
        else:
            lines.append(f"{names[i['id']]} = {i.get('value')!r}")
            texts[i["label"]] = names[i["id"]]
    steps = order(model)
    last = {s["id"] for s in steps} - {r for s in steps for r in refs(model, s)}
    labels = {n["label"]: k for k, n in nodes(model).items()}
    for s in steps:
        tool, args = tools.get(s["tool"]), []
        for key, v in s["values"].items():
            def ref(x):
                return names[x["from"]] + (f"[{x['output']}]" if x.get("output") else "")
            if isinstance(v, dict):
                text = ref(v)
            elif isinstance(v, list):
                text = f"[{', '.join(map(ref, v))}]"
            elif isinstance(v, str) and _NAME.search(v):
                whole = _NAME.fullmatch(v)
                text = texts[whole[1]] if whole else " + ".join(
                    f"str({texts[p]})" if n % 2 else repr(p) for n, p in enumerate(_NAME.split(v)) if p)
            else:
                text = repr(v)
            args.append(f"{key}={text}")
            if tool.param(key)[2] == "formula":
                pairs = ", ".join(f"{n!r}: {names[labels[n]]}" for n in dict.fromkeys(_RASTER.findall(v)))
                args.append(f"rasterler={{{pairs}}}")
        names[s["id"]] = var(s["label"])
        lines.append(f"{names[s['id']]} = pafta.calistir({s['tool']!r}, {', '.join(args)})")
        if s.get("keep") or s["id"] in last:
            lines.append(f"pafta.ekle({names[s['id']]}, {s['label']!r})")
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
