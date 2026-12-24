"""İş akışı: sırayla izlenen görev adımları. Projeyle saklanır, dosya olarak paylaşılır."""
import datetime
import json
from pathlib import Path

from . import tools
from .core import PaftaError


def step(title, text="", tool="", who=""):
    return {"title": title, "text": text, "tool": tool, "who": who, "done": "", "note": ""}


def new(name="Yeni iş akışı"):
    return {"name": name, "steps": []}


def clean(items):
    """Projeden ya da dosyadan gelen akışları denetler; bilinmeyen araç adımı araçsız kalır."""
    out = []
    for w in items if isinstance(items, list) else []:
        if not isinstance(w, dict) or not isinstance(w.get("steps"), list):
            continue
        steps = []
        for s in w["steps"]:
            if isinstance(s, dict) and s.get("title"):
                good = {**step(""), **{k: str(s.get(k) or "") for k in ("title", "text", "tool", "who", "done", "note")}}
                good["tool"] = good["tool"] if good["tool"] in tools.ALL else ""
                steps.append(good)
        out.append({"name": str(w.get("name") or "İş akışı"), "steps": steps})
    return out


def current(flow):
    """Bitmemiş ilk adımın sırası; hepsi bittiyse None."""
    return next((i for i, s in enumerate(flow["steps"]) if not s["done"]), None)


def finish(flow, i, note=None, when=None):
    s = flow["steps"][i]
    s["done"] = (when or datetime.datetime.now()).strftime("%d.%m.%Y %H:%M")
    if note is not None:
        s["note"] = note


def reopen(flow, i=None):
    """Bir adımı ya da (i yoksa) bütün akışı yeniden açar."""
    for n, s in enumerate(flow["steps"]):
        if i is None or n == i:
            s["done"] = ""
            if i is None:
                s["note"] = ""


def tool_ran(flow, key):
    """Sıradaki adımın aracı başarıyla çalıştıysa adımı bitirir."""
    i = current(flow)
    if i is not None and flow["steps"][i]["tool"] == key:
        finish(flow, i)
        return True
    return False


def from_history(entries, name="Geçmişten iş akışı"):
    flow = new(name)
    flow["steps"] = [step(tools.get(e["tool"]).title, tools.get(e["tool"]).note, e["tool"]) for e in entries]
    return flow


def save(flow, path, blank=True):
    """blank: tamamlanma bilgisi ve notlar olmadan, şablon olarak."""
    steps = [{**s, "done": "", "note": ""} if blank else s for s in flow["steps"]]
    try:
        Path(path).write_text(json.dumps({"pafta_is_akisi": 1, "name": flow["name"], "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as exc:
        raise PaftaError(f"İş akışı yazılamadı: {exc}") from exc


def load(path):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        assert body["pafta_is_akisi"]
        return clean([body])[0]
    except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError) as exc:
        raise PaftaError("Bu dosya bir iş akışı değil.") from exc
