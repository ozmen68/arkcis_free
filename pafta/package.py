"""Proje paketi: haritalar, sayfa düzenleri ve bütün veriler tek dosyada. Ayrıca katman görünümü dosyası."""
import copy
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import rasterio

from . import core, diagrams
from .core import PaftaError

EXT, STYLE_EXT = ".paftapaket", ".paftakatman"
SHAPE = {".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".sbn", ".sbx", ".qix"}
MAX_ENTRIES = 100_000


def _files(layer):
    """Katmanın kaynağını oluşturan dosyalar (yan dosyalarla birlikte)."""
    path = Path(layer.path)
    if layer.raster:
        with rasterio.open(path) as src:
            found = [Path(f) for f in src.files]
        return [f for f in found if f.is_file()] or [path]
    if path.is_dir():
        return [f for f in sorted(path.rglob("*")) if f.is_file() and f.suffix != ".lock"]
    if path.suffix.lower() == ".shp":
        return [f for f in sorted(path.parent.iterdir()) if f.stem == path.stem and f.suffix.lower() in SHAPE]
    return [f for f in (path, path.with_name(path.name + "-wal")) if f.is_file()]


def _size(files):
    return sum(f.stat().st_size for f in files)


def contents(layers):
    """Pakete girecekler: (katman adı, nasıl eklenir, bayt)"""
    out, seen = [], set()
    for l in layers:
        if l.online:
            out.append((l.name, "Bağlantı olarak (çevrimiçi)", 0))
        elif l.source is not None or l.dirty and not l.raster:
            out.append((l.name, "Kopya: " + ("veritabanından" if l.source is not None else "düzenlenmiş hali"), 0))
        elif not l.path or not Path(l.path).exists():
            raise PaftaError(f"“{l.name}” katmanının dosyası bulunamadı: {l.path}")
        else:
            first = l.path not in seen
            seen.add(l.path)
            out.append((l.name, f"Dosyasıyla: {Path(l.path).name}", _size(_files(l)) if first else 0))
    return out


def pack(path, name, maps, layouts=(), active=0, history=(), extra=None):
    """maps: (ad, katmanlar, crs, görünüm) listesi. Yarım kalırsa hedefte dosya bırakmaz."""
    path = Path(path)
    contents([l for m in maps for l in m[1]])
    name = "".join(c if c.isalnum() or c in " -_" else "_" for c in name).strip() or "proje"
    fd, half = tempfile.mkstemp(suffix=EXT, dir=path.parent)
    os.close(fd)
    try:
        with tempfile.TemporaryDirectory(prefix="pafta_paket_") as tmp, zipfile.ZipFile(half, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            tmp, placed = Path(tmp), {}

            def move(layer):
                twin = copy.copy(layer)
                if layer.online:
                    return twin
                if layer.source is not None:
                    twin.source, twin.dirty = None, True
                    return twin
                if layer.dirty and not layer.raster:
                    return twin
                source = Path(layer.path)
                if layer.path not in placed:
                    folder, files = Path("veri") / str(len(placed) + 1), _files(layer)
                    root = Path(os.path.commonpath([str(source.parent), *(str(f.parent) for f in files)]))
                    for f in files:
                        z.write(f, (folder / f.relative_to(root)).as_posix())
                    placed[layer.path] = tmp / folder / source.relative_to(root)
                twin.path = str(placed[layer.path])
                if layer.raster:
                    twin.raster = twin.path
                return twin
            first, *rest = [(n, [move(l) for l in layers], crs, view) for n, layers, crs, view in maps]
            core.save_project(tmp / f"{name}.pafta", first[1], first[2], first[3], layouts, first[0], rest, active, history, extra)
            for f in sorted(tmp.iterdir()):
                if f.is_file():
                    z.write(f, f.name)
        os.replace(half, path)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        raise PaftaError(f"Paket hazırlanamadı.\n{exc}") from exc
    finally:
        Path(half).unlink(missing_ok=True)
    return path.stat().st_size


def unpack(path, folder):
    """Paketi boş ya da yeni bir klasöre açar; proje dosyasının yolunu verir."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise PaftaError("Klasör boş değil. Paket için yeni ya da boş bir klasör seç.")
    try:
        with zipfile.ZipFile(path) as z:
            entries = z.infolist()
            projects = [e.filename for e in entries if "/" not in e.filename and e.filename.endswith(".pafta")]
            root = folder.resolve()
            if len(projects) != 1 or len(entries) > MAX_ENTRIES or any(not (root / e.filename).resolve().is_relative_to(root) for e in entries):
                raise PaftaError("Bu dosya bir Pafta paketi değil.")
            need = sum(e.file_size for e in entries)
            folder.mkdir(parents=True, exist_ok=True)
            if need > shutil.disk_usage(folder).free:
                raise PaftaError(f"Diskte yer yok. Paket açılınca {core.fmt(need / 1e6, 0)} MB yer kaplıyor.")
            z.extractall(folder)
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise PaftaError(f"Paket açılamadı: {Path(path).name}\n{exc}") from exc
    return folder / projects[0]


def save_style(layer, path):
    body = {"pafta_katman": 1, "tür": layer.kind, **{k: getattr(layer, k) for k in core.Layer.STYLE if k not in ("name", "visible")}}
    try:
        Path(path).write_text(json.dumps(body, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    except OSError as exc:
        raise PaftaError(f"Görünüm yazılamadı: {exc}") from exc


def load_style(layer, path):
    """Görünümü uygular. Katmanda olmayan alanlara bağlı ayarları atlar ve adlarını döndürür."""
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        assert body["pafta_katman"] and (body["tür"] == "raster") == bool(layer.raster)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PaftaError("Bu dosya bir katman görünümü değil.") from exc
    except AssertionError as exc:
        raise PaftaError("Raster görünümü vektör katmana, vektör görünümü rastere uygulanamaz.") from exc
    skipped = []
    if layer.gdf is not None:
        for key in ("label_field", "cat_field", "time_field"):
            if body.get(key) and body[key] not in layer.gdf:
                skipped.append(body.pop(key))
        if body.get("grad") and body["grad"].get("field") not in layer.gdf:
            skipped.append(body.pop("grad")["field"])
        if body.get("symbol"):
            try:
                diagrams.check(layer, dict(body["symbol"]))
            except (PaftaError, KeyError, TypeError):
                skipped.append(diagrams.TITLES.get(body.pop("symbol").get("kind"), "özel gösterim"))
    core._apply_style(layer, body)
    return list(dict.fromkeys(skipped))
