"""Web haritası: tarayıcıda açılan, kurulum istemeyen tek dosyalık etkileşimli harita."""
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from . import core, diagrams, edit, render
from .core import PaftaError

TEMPLATE = Path(__file__).with_name("webmap.html")
MERCATOR, EDGE = 3857, 20037508.342789244
MAX_FEATURES, MAX_BYTES, IMAGE = 200_000, 80_000_000, 2048
DASH = {"kesikli": [8, 5], "noktalı": [2, 4], "kesik-nokta": [8, 4, 2, 4]}


def plain(values):
    """Sütunu JSON'a yazılabilecek değerlere çevirir."""
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        day = (s.dropna().dt.normalize() == s.dropna()).all()
        return [None if pd.isna(v) else v.strftime("%d.%m.%Y" if day else "%d.%m.%Y %H:%M") for v in s]
    out = []
    for v in s:
        if v is None or v is pd.NA or isinstance(v, float) and not np.isfinite(v) or v is pd.NaT:
            out.append(None)
        elif isinstance(v, (bool, np.bool_)):
            out.append("Evet" if v else "Hayır")
        elif isinstance(v, (int, np.integer)):
            out.append(int(v) if abs(int(v)) < 2**53 else str(v))
        elif isinstance(v, (float, np.floating)):
            out.append(float(f"{v:.10g}"))
        else:
            out.append(str(v))
    return out


def _rings(geom, origin):
    parts = shapely.get_parts(geom)
    if shapely.get_type_id(parts[0]) == 3:
        parts = shapely.get_rings(parts)
    return [np.round(shapely.get_coordinates(p) - origin, 2).ravel().tolist() for p in parts]


def _vector(layer, origin, fields, detail):
    crs = core.parse_crs(MERCATOR)
    arr = layer.geoms(crs)[0]
    if detail:
        arr = shapely.simplify(arr, detail)
    colours, sizes = layer.feature_colors(), layer.feature_sizes()
    table = sorted({layer.color} if colours is None else set(colours))
    index = {c: i for i, c in enumerate(table)}
    labels = [""] * len(arr)
    if layer.label_expr or layer.label_field in layer.gdf:
        values = edit.evaluate(layer.gdf, layer.label_expr) if layer.label_expr else layer.gdf[layer.label_field]
        labels = [render.format_value(v) for v in values]
    columns = [plain(layer.gdf[f]) for f in fields]
    feats, kinds = [], []
    off = diagrams.hidden(layer)
    for i, geom in enumerate(arr):
        if geom is None or geom.is_empty or (off is not None and off[i]):
            continue
        # karışık koleksiyonlar türlerine ayrılır
        groups = {}
        todo = list(shapely.get_parts(geom))
        while todo:
            g = todo.pop(0)
            if shapely.get_type_id(g) > 3:
                todo = list(shapely.get_parts(g)) + todo
            elif not g.is_empty:
                groups.setdefault(int(shapely.get_dimensions(g)), []).append(g)
        for dim, parts in groups.items():
            whole = parts[0] if len(parts) == 1 else shapely.geometrycollections(parts)
            f = {"t": dim, "c": _rings(whole, origin), "k": index[layer.color if colours is None else colours[i]], "p": [c[i] for c in columns]}
            if sizes is not None:
                f["s"] = float(sizes[i])
            if labels[i]:
                f["l"] = labels[i]
                if dim:
                    spot = shapely.point_on_surface(whole if dim == 2 or len(parts) == 1 else parts[0])
                    f["a"] = np.round(shapely.get_coordinates(spot)[0] - origin, 2).tolist()
            feats.append(f)
            kinds.append(dim)
    return {"feats": feats, "colors": table, "fields": [str(f) for f in fields], "shape": max(kinds, default=2), "size": layer.size, "width": layer.width,
            "fill": 0 if layer.pattern == "boş" else layer.fill, "dash": DASH.get(layer.line_style), "labelSize": layer.label_size, "labelColor": layer.label_color}


def _raster(layer):
    from PIL import Image
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtCore import Qt
    crs = core.parse_crs(MERCATOR)
    box = layer.extent(crs)
    w, h = box[2] - box[0], box[3] - box[1]
    k = IMAGE / max(w, h)
    w, h = max(1, round(w * k)), max(1, round(h * k))
    img = QImage(w, h, QImage.Format_RGBA8888)
    img.fill(Qt.transparent)
    p = QPainter(img)
    seen = layer.snapshot()
    seen.opacity, seen.visible, seen.min_scale, seen.max_scale = 1.0, True, 0, 0
    errors = render.draw_map(p, [seen], crs, box, w, h, 1.0, False)
    p.end()
    if errors:
        raise PaftaError("\n".join(errors))
    data = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, :w * 4].reshape(h, w, 4)
    out = io.BytesIO()
    Image.fromarray(data).save(out, "WEBP", quality=88)
    return {"image": "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode(), "box": [float(v) for v in box]}


def build(title, layers, crs, extent, base=None, hide=(), detail=0.0):
    """Sayfanın metni. base: (adres, en büyük düzey, kaynak notu). hide: (katman adı, alan) çiftleri; bu alanlar dosyaya hiç yazılmaz."""
    layers = [l.filtered() for l in layers if not l.online and l.kind != "table"]
    if not layers:
        raise PaftaError("Web haritası için en az bir vektör ya da raster katman gerekir.")
    if any(l.crs is None for l in layers):
        raise PaftaError("Koordinat sistemi tanımsız katman var: " + ", ".join(l.name for l in layers if l.crs is None))
    count = sum(len(l.gdf) for l in layers if l.gdf is not None)
    if count > MAX_FEATURES:
        raise PaftaError(f"Web haritası en fazla {core.fmt(MAX_FEATURES, 0)} nesne taşır; seçilen katmanlarda {core.fmt(count, 0)} var.")
    view = shapely.box(*extent)
    if crs is not None:
        from pyproj import Transformer
        view = shapely.box(*Transformer.from_crs(crs, MERCATOR, always_xy=True).transform_bounds(*extent, densify_pts=21))
    view = np.array(view.bounds)
    if not np.isfinite(view).all():
        view = np.array([-EDGE, -EDGE, EDGE, EDGE])
    origin = np.round((view[:2] + view[2:]) / 2)
    items, notes = [], []
    for l in layers:
        try:
            body = _raster(l) if l.raster else _vector(l, origin, [f for f in l.fields if (l.name, f) not in hide], detail)
        except PaftaError as exc:
            raise PaftaError(f"{l.name}: {exc}") from exc
        items.append({"name": l.name, "visible": bool(l.visible), "opacity": l.opacity, "legend": [] if l.symbol and l.symbol["kind"] not in (diagrams.RULES, diagrams.TWO) else [[str(n), c] for n, c, _ in l.legend()], "far": l.min_scale, "near": l.max_scale, **body})
        notes.append(l.attribution)
    data = {"title": title, "layers": items, "origin": origin.tolist(), "extent": view.tolist(), "notes": [n for n in dict.fromkeys(notes) if n],
            "base": {"url": base[0], "zmax": base[1], "note": base[2]} if base else None}
    # </script> ya da <!-- içeren veriler sayfayı bozamaz
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=float).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    if len(text) > MAX_BYTES:
        raise PaftaError(f"Sayfa çok büyük oluyor ({core.fmt(len(text) / 1e6, 0)} MB). Katman azalt ya da sadeleştirme uzaklığını büyüt.")
    page = TEMPLATE.read_text(encoding="utf-8")
    head, tail = page.split("__DATA__")
    return head.replace("__TITLE__", html.escape(title)) + text + tail


def write(path, *args, **more):
    text = build(*args, **more)
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise PaftaError(f"Web haritası yazılamadı: {exc}") from exc
    return len(text.encode())
