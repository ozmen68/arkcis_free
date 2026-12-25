"""Konumlu PDF: çıktıya koordinat ekleme ve PDF haritaları açma.

Koordinat bilgisi ISO 32000-2'deki /VP ve /Measure (/GEO) sözlükleridir; Adobe Acrobat, Avenza Maps ve CBS programları okur."""
import re
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.control import GroundControlPoint
from rasterio.transform import from_gcps

from .core import PaftaError

POINT = 72 / 25.4       # mm -> nokta


def _text(s):
    return b"<FEFF" + str(s).encode("utf-16-be").hex().upper().encode() + b">"


def _viewport(name, rect, extent, crs):
    """rect: sayfada (sol, alt, sağ, üst) nokta; extent: haritanın koordinatları."""
    base = crs.geodetic_crs
    to = Transformer.from_crs(crs, base, always_xy=True)
    w, s, e, n = extent
    steps = np.linspace(0, 1, 3)                    # köşeler ve kenar ortaları: izdüşümün eğriliği de taşınsın
    ring = [(0, t) for t in steps] + [(t, 1) for t in steps[1:]] + [(1, t) for t in steps[::-1][1:]] + [(t, 0) for t in steps[::-1][1:-1]]
    if crs.is_geographic:
        ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    lon, lat = to.transform([w + (e - w) * x for x, _ in ring], [s + (n - s) * y for _, y in ring])
    if not np.isfinite([*lon, *lat]).all():
        return None
    code = crs.to_epsg()
    try:
        wkt = crs.to_wkt("WKT1_ESRI")
    except Exception:
        wkt = crs.to_wkt()
    num = lambda v: b" ".join(b"%.10f" % x for x in v)
    gcs = b"<< /Type /%s %s/WKT (%s) >>" % (b"GEOGCS" if crs.is_geographic else b"PROJCS", b"/EPSG %d " % code if code else b"",
                                          re.sub(rb"([()\\])", rb"\\\1", wkt.encode("ascii", "replace")))
    return (b"<< /Type /Viewport /BBox [%s] /Name %s /Measure << /Type /Measure /Subtype /GEO /Bounds [0 0 0 1 1 1 1 0] /GPTS [%s] /LPTS [%s] /GCS %s >> >>"
            % (num(rect), _text(name), num(v for p in zip(lat, lon) for v in p), num(v for p in ring for v in p), gcs))


def mark(path, pages):
    """Qt'nin yazdığı PDF'e sayfa başına harita çerçevelerini ekler. pages: [[(ad, (x, y, w, h) mm, sayfa yüksekliği mm, extent, crs)]]"""
    data = Path(path).read_bytes()
    found = list(re.finditer(rb"\n(\d+) 0 obj\n<<\n/Type /Page\n.*?\n>>\nendobj\n", data, re.S))
    start = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data)
    trailer = re.search(rb"trailer\s*<<(.*)>>\s*startxref", data, re.S)
    if len(found) != len(pages) or not start or not trailer:
        return False                                # beklenmeyen yapı: PDF olduğu gibi kalır
    out, table = bytearray(data.replace(b"%PDF-1.4", b"%PDF-1.7", 1)), []
    for m, maps in zip(found, pages):
        views = [_viewport(name, (x * POINT, (H - y - h) * POINT, (x + w) * POINT, (H - y) * POINT), ext, crs) for name, (x, y, w, h), H, ext, crs in maps if crs is not None]
        views = [v for v in views if v]
        if not views:
            continue
        table.append((int(m[1]), len(out)))
        body = m[0][1:]
        end = body.rindex(b">>\nendobj")
        out += body[:end] + b"/VP [ " + b"\n".join(views) + b" ]\n" + body[end:]
    if not table:
        return False
    at = len(out)
    out += b"xref\n" + b"".join(b"%d 1\n%010d 00000 n \n" % t for t in table)
    out += b"trailer\n<<" + trailer[1] + b"/Prev " + start[1] + b"\n>>\nstartxref\n%d\n%%%%EOF\n" % at
    Path(path).write_bytes(out)
    return True


# --- açma -----------------------------------------------------------------------
def _reader(path):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        r = PdfReader(str(path))
        if r.is_encrypted and not r.decrypt(""):
            raise PaftaError("Bu PDF parolayla korunuyor.")
        return r, len(r.pages)
    except (PyPdfError, OSError, ValueError, KeyError) as exc:
        raise PaftaError(f"PDF okunamadı: {Path(path).name}\n{exc}") from exc


def pages(path):
    """[(sayfa adı, konumlu mu)]"""
    r, n = _reader(path)
    return [(f"{i + 1}. sayfa" + (", koordinatlı" if (g := bool(_views(r.pages[i]))) else ""), g) for i in range(min(n, 500))]


def _floats(v):
    return [float(x.get_object() if hasattr(x, "get_object") else x) for x in v.get_object()]


def _views(page):
    """Koordinat taşıyan çerçeveler, büyükten küçüğe: [(bbox, lpts, gpts, gcs)]"""
    out = []
    try:
        found = page.get("/VP")
        for v in found.get_object() if found is not None else []:
            v = v.get_object()
            m = v.get("/Measure")
            m = m.get_object() if m is not None else {}
            if m.get("/Subtype") == "/GEO" and "/GPTS" in m:
                box = _floats(v["/BBox"])
                gpts = np.reshape(_floats(m["/GPTS"]), (-1, 2))
                lpts = np.reshape(_floats(m["/LPTS"]) if "/LPTS" in m else [0, 0, 0, 1, 1, 1, 1, 0], (-1, 2))
                if len(gpts) == len(lpts) >= 3:
                    out.append((box, lpts, gpts, m["/GCS"].get_object() if "/GCS" in m else {}))
    except (KeyError, ValueError, TypeError, AttributeError):
        return []
    return sorted(out, key=lambda v: -abs((v[0][2] - v[0][0]) * (v[0][3] - v[0][1])))


def _crs(gcs):
    code, wkt = gcs.get("/EPSG"), gcs.get("/WKT")
    for text in (int(code) if code else None, str(wkt) if wkt else None):
        if text:
            try:
                return CRS.from_user_input(text)
            except Exception:
                continue
    return CRS.from_epsg(4326)


def convert(path, out, page=1, dpi=200, crop=True):
    """Sayfayı GeoTIFF'e çizer; koordinatı varsa harita çerçevesine kırpar ve yerine oturtur. Dönüş: konumlu mu."""
    import pypdfium2 as pdfium
    if not 30 <= dpi <= 1200:
        raise PaftaError("Çözünürlük 30 ile 1200 dpi arasında olmalı.")
    r, count = _reader(path)
    if not 1 <= page <= count:
        raise PaftaError(f"Bu PDF'te {count} sayfa var.")
    p = r.pages[page - 1]
    views = _views(p)
    try:
        doc = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        raise PaftaError(f"PDF okunamadı: {Path(path).name}\n{exc}") from exc
    try:
        sheet = doc[page - 1]
        k, (w, h) = dpi / 72, sheet.get_size()
        if w * h * k * k > 400e6:
            raise PaftaError(f"{dpi:.0f} dpi bu sayfa için çok büyük. En fazla {int(72 * (400e6 / (w * h)) ** .5)} dpi yaz.")
        img = sheet.render(scale=k, rev_byteorder=True).to_numpy()[..., :3]
    finally:
        doc.close()
    left, bottom = float(p.cropbox.left), float(p.cropbox.bottom)
    turn = int(p.get("/Rotate", 0) or 0) % 360
    profile = {"driver": "GTiff", "dtype": "uint8", "count": 3, "compress": "deflate", "tiled": True, "photometric": "RGB"}
    if views:
        box, lpts, gpts, gcs = views[0]
        crs = _crs(gcs)
        x0, x1, y0, y1 = min(box[0], box[2]), max(box[0], box[2]), min(box[1], box[3]), max(box[1], box[3])
        px, py = x0 + lpts[:, 0] * (x1 - x0) - left, y0 + lpts[:, 1] * (y1 - y0) - bottom
        place = lambda x, y: {90: (y, x), 180: (w - x, y), 270: (w - y, h - x)}.get(turn, (x, h - y))
        col, row = place(px, py)
        X, Y = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True).transform(gpts[:, 1], gpts[:, 0])
        tf = from_gcps([GroundControlPoint(b * k, a * k, x, y) for a, b, x, y in zip(col, row, X, Y)])
        miss = np.hypot(*(np.array(tf @ (col * k, row * k)) - [X, Y])).max()
        if miss > 5 * abs(tf.a):
            views = []                              # köşeler düzgün bir dönüşüme uymuyor
    if views:
        c, d = place(np.array([x0, x1]) - left, np.array([y0, y1]) - bottom)
        c0, c1 = (int(round(v)) for v in (max(0, min(c) * k), min(img.shape[1], max(c) * k)))
        r0, r1 = (int(round(v)) for v in (max(0, min(d) * k), min(img.shape[0], max(d) * k)))
        if crop and c1 - c0 > 1 and r1 - r0 > 1:
            img, tf = img[r0:r1, c0:c1], tf * rasterio.Affine.translation(c0, r0)
        profile |= {"crs": rasterio.crs.CRS.from_wkt(crs.to_wkt()), "transform": tf}
    with rasterio.open(out, "w", height=img.shape[0], width=img.shape[1], **profile) as dst:
        dst.write(np.moveaxis(img, 2, 0))
    return bool(views)
