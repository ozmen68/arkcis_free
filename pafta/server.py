"""Haritayı ağda yayınlar: web haritası, WMS 1.1.1/1.3.0 ve OGC API - Features. Yalnızca okunur."""
import json
import os
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, quote, urlsplit
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import shapely
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from . import __version__, core, render, webmap
from .core import PaftaError

MAX_SIZE, MAX_ITEMS, PAGE = 4096, 10_000, 100
CONFORMS = [f"http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/{c}" for c in ("core", "geojson")]


class _Bad(Exception):
    def __init__(self, text, code=400, name="InvalidParameterValue"):
        super().__init__(text)
        self.code, self.name = code, name


class Site(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"       # Windows'ta bu ayar dolu kapıyı ikinci programa da verir


def addresses():
    """Bu bilgisayarın yerel ağdaki adresi; paket gönderilmez."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Publisher:
    """Açıldığı andaki veriyi yayınlar; sonraki düzenlemeler için yeniden başlatılır."""

    def __init__(self, title, layers, crs, extent, port=8080, shared=False, base=None):
        self.title, self.crs, self.shared = title, crs, shared
        self.layers, self.ids = {}, {}
        for l in layers:
            if l.kind == "table" or l.online:
                continue
            if l.crs is None:
                raise PaftaError(f"{l.name}: koordinat sistemi tanımsız.")
            twin = l.filtered().snapshot()
            twin.visible, twin._cache, twin.window = True, {}, None
            if twin.gdf is not None:
                twin.gdf = twin.gdf.copy()
            key = base_key = re.sub(r"\W+", "_", l.name).strip("_").lower() or "katman"
            n = 2
            while key in self.layers:
                key, n = f"{base_key}_{n}", n + 1
            self.layers[key] = twin
        self.page = webmap.build(title, list(self.layers.values()), crs, extent, base).encode()
        self.codes = list(dict.fromkeys(["EPSG:3857", "EPSG:4326", *([f"EPSG:{crs.to_epsg()}"] if crs is not None and crs.to_epsg() else [])]))
        self.world = {}
        for key, l in self.layers.items():
            b = l.extent(core.parse_crs(4326))
            self.world[key] = [float(v) for v in b] if b is not None and np.isfinite(b).all() else [-180.0, -90.0, 180.0, 90.0]
        self._drawing, self._sets, self._features = threading.Lock(), {}, {}
        me = self

        class Handler(BaseHTTPRequestHandler):
            server_version, sys_version, timeout = f"Pafta/{__version__}", "", 30

            def do_GET(self):
                me.answer(self)
            do_HEAD = do_GET

            def log_message(self, *_):
                pass
        try:
            self.http = Site(("0.0.0.0" if shared else "127.0.0.1", port), Handler)
        except OSError as exc:
            raise PaftaError(f"{port} numaralı kapı kullanılamıyor. Başka bir numara dene.\n{exc}") from exc
        self.http.daemon_threads = True
        self.port = self.http.server_address[1]
        self.url = f"http://{addresses() if shared else 'localhost'}:{self.port}/"
        self.hits = 0
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.http.shutdown()
        self.http.server_close()

    # --- istekler
    def answer(self, h):
        self.hits += 1
        host = h.headers.get("Host", "")
        try:
            if not self.shared and host.rsplit(":", 1)[0] not in ("localhost", "127.0.0.1"):
                raise _Bad("Bu yayın yalnızca bu bilgisayara açık.", 403)
            if not re.fullmatch(r"[\w.\-\[\]:]+", host):
                raise _Bad("Geçersiz istek.", 400)
            parts = urlsplit(h.path)
            q = {k.lower(): v for k, v in parse_qsl(parts.query, keep_blank_values=True)}
            body, kind = self.route(parts.path.rstrip("/"), q, f"http://{host}")
            code = 200
        except _Bad as exc:
            code = exc.code
            if h.path.lower().startswith("/wms"):
                body = (f'<?xml version="1.0" encoding="UTF-8"?><ServiceExceptionReport version="1.3.0" xmlns="http://www.opengis.net/ogc">'
                        f'<ServiceException code={quoteattr(exc.name)}>{escape(str(exc))}</ServiceException></ServiceExceptionReport>').encode()
                kind, code = "text/xml", 200 if code == 400 else code
            else:
                body, kind = json.dumps({"code": exc.name, "description": str(exc)}, ensure_ascii=False).encode(), "application/json"
        except Exception as exc:  # tek bir istek sunucuyu durdurmasın
            code, kind, body = 500, "text/plain; charset=utf-8", f"Hata: {type(exc).__name__}".encode()
        try:
            h.send_response(code)
            h.send_header("Content-Type", kind)
            h.send_header("Content-Length", str(len(body)))
            h.send_header("Access-Control-Allow-Origin", "*")
            h.send_header("X-Content-Type-Options", "nosniff")
            h.end_headers()
            if h.command != "HEAD":
                h.wfile.write(body)
        except OSError:         # istemci beklemeden ayrıldı
            pass

    def route(self, path, q, root):
        if path == "":
            return self.page, "text/html; charset=utf-8"
        if path == "/wms":
            return self.wms(q, root)
        if path == "/ogc" or path.startswith("/ogc/"):
            body = self.ogc([p for p in path.split("/")[2:] if p], q, root + "/ogc")
            kind = "application/geo+json" if body.get("type") in ("FeatureCollection", "Feature") else "application/json"
            return json.dumps(body, ensure_ascii=False).encode(), kind
        raise _Bad("Sayfa bulunamadı.", 404, "NotFound")

    # --- WMS
    def wms(self, q, root):
        what = q.get("request", "").lower()
        if what in ("getcapabilities", "capabilities"):
            return self.capabilities(root, q.get("version", "1.3.0").startswith("1.1")), "text/xml"
        if what == "getmap":
            return self.get_map(q)
        raise _Bad("Desteklenen istekler: GetCapabilities ve GetMap.", name="OperationNotSupported")

    def capabilities(self, root, old):
        link = f'<OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" xlink:type="simple" xlink:href={quoteattr(root + "/wms?")}/>'
        get = f"<DCPType><HTTP><Get>{link}</Get></HTTP></DCPType>"
        tag = "SRS" if old else "CRS"

        def box(b):
            if old:
                return f'<LatLonBoundingBox minx="{b[0]}" miny="{b[1]}" maxx="{b[2]}" maxy="{b[3]}"/>'
            return (f"<EX_GeographicBoundingBox><westBoundLongitude>{b[0]}</westBoundLongitude><eastBoundLongitude>{b[2]}</eastBoundLongitude>"
                    f"<southBoundLatitude>{b[1]}</southBoundLatitude><northBoundLatitude>{b[3]}</northBoundLatitude></EX_GeographicBoundingBox>")
        every = np.array(list(self.world.values()))
        whole = [*every[:, :2].min(0), *every[:, 2:].max(0)]
        items = "".join(f"<Layer><Name>{escape(k)}</Name><Title>{escape(l.name)}</Title>{box(self.world[k])}</Layer>" for k, l in self.layers.items())
        name, version, ns = ("WMT_MS_Capabilities", "1.1.1", "") if old else ("WMS_Capabilities", "1.3.0", ' xmlns="http://www.opengis.net/wms"')
        return (f'<?xml version="1.0" encoding="UTF-8"?><{name} version="{version}"{ns}><Service><Name>{"OGC:WMS" if old else "WMS"}</Name>'
                f"<Title>{escape(self.title)}</Title>{link}<MaxWidth>{MAX_SIZE}</MaxWidth><MaxHeight>{MAX_SIZE}</MaxHeight></Service><Capability><Request>"
                f"<GetCapabilities><Format>text/xml</Format>{get}</GetCapabilities><GetMap><Format>image/png</Format><Format>image/jpeg</Format>{get}</GetMap></Request>"
                f"<Exception><Format>XML</Format></Exception><Layer><Title>{escape(self.title)}</Title>{''.join(f'<{tag}>{c}</{tag}>' for c in self.codes)}{box(whole)}{items}</Layer>"
                f"</Capability></{name}>").encode()

    def get_map(self, q):
        code = (q.get("crs") or q.get("srs") or "").upper()
        if code not in self.codes:
            raise _Bad(f"Desteklenen koordinat sistemleri: {', '.join(self.codes)}", name="InvalidCRS")
        names = [n for n in q.get("layers", "").split(",") if n]
        if not names or any(n not in self.layers for n in names):
            raise _Bad("Katman bulunamadı.", name="LayerNotDefined")
        try:
            w, h = int(q["width"]), int(q["height"])
            box = [float(v) for v in q["bbox"].split(",")]
            assert 0 < w <= MAX_SIZE and 0 < h <= MAX_SIZE and len(box) == 4 and np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]
        except (KeyError, ValueError, AssertionError) as exc:
            raise _Bad("BBOX, WIDTH ya da HEIGHT geçersiz.") from exc
        crs = core.parse_crs(code.split(":")[1])
        if q.get("version", "1.3.0") >= "1.3" and crs.axis_info[0].direction == "north":
            box = [box[1], box[0], box[3], box[2]]      # 1.3.0 bu sistemlerde önce kuzeyi yazar
        jpeg = q.get("format", "image/png").lower() in ("image/jpeg", "image/jpg")
        clear = q.get("transparent", "false").lower() == "true" and not jpeg
        img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent if clear else QColor("white"))
        with self._drawing:         # koordinat sistemi başına ayrı dizin; ana pencerenin önbelleğine dokunulmaz
            if code not in self._sets:
                self._sets[code] = {}
                for k, l in self.layers.items():
                    twin = l.snapshot()
                    twin._cache = {}
                    self._sets[code][k] = twin
            p = QPainter(img)
            errors = render.draw_map(p, [self._sets[code][n] for n in reversed(names)], crs, box, w, h, 1.0, False)
            p.end()
        if errors:
            raise _Bad("; ".join(errors), 500, "NoApplicableCode")
        out = QBuffer()
        out.open(QIODevice.WriteOnly)
        img.save(out, "JPG" if jpeg else "PNG")
        return bytes(out.data()), "image/jpeg" if jpeg else "image/png"

    # --- OGC API - Features
    def ogc(self, path, q, root):
        def link(href, rel, kind="application/json"):
            return {"href": href, "rel": rel, "type": kind}
        if not path:
            return {"title": self.title, "description": "Pafta yayını", "links": [link(root, "self"), link(root + "/conformance", "conformance"), link(root + "/collections", "data")]}
        if path == ["conformance"]:
            return {"conformsTo": CONFORMS}
        if path[0] != "collections":
            raise _Bad("Sayfa bulunamadı.", 404, "NotFound")
        vectors = {k: l for k, l in self.layers.items() if l.kind == "vector"}

        def about(k):
            at = f"{root}/collections/{quote(k)}"
            return {"id": k, "title": vectors[k].name, "itemType": "feature", "extent": {"spatial": {"bbox": [self.world[k]], "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}},
                    "links": [link(at, "self"), link(at + "/items", "items", "application/geo+json")]}
        if len(path) == 1:
            return {"collections": [about(k) for k in vectors], "links": [link(root + "/collections", "self")]}
        from urllib.parse import unquote
        key = unquote(path[1])
        if key not in vectors:
            raise _Bad("Katman bulunamadı.", 404, "NotFound")
        if len(path) == 2:
            return about(key)
        if path[2] != "items" or len(path) > 4:
            raise _Bad("Sayfa bulunamadı.", 404, "NotFound")
        geoms, tree, columns = self.features(key)

        def feature(i):
            g = geoms[i]
            return {"type": "Feature", "id": int(i) + 1, "geometry": json.loads(shapely.to_geojson(g)) if g is not None else None, "properties": {n: c[i] for n, c in columns.items()}}
        if len(path) == 4:
            if not path[3].isdigit() or not 1 <= int(path[3]) <= len(geoms):
                raise _Bad("Kayıt bulunamadı.", 404, "NotFound")
            return feature(int(path[3]) - 1)
        try:
            limit, offset = min(int(q.get("limit", PAGE)), MAX_ITEMS), int(q.get("offset", 0))
            box = [float(v) for v in q["bbox"].split(",")] if q.get("bbox") else None
            assert limit > 0 and offset >= 0 and (box is None or len(box) == 4 and np.isfinite(box).all())
        except (ValueError, AssertionError) as exc:
            raise _Bad("bbox, limit ya da offset geçersiz.") from exc
        rows = np.arange(len(geoms)) if box is None else np.sort(tree.query(shapely.box(*box), predicate="intersects"))
        own = [n for n in columns if n.lower() in q and n.lower() not in ("bbox", "limit", "offset", "f")]
        for n in own:               # alan=değer süzgeci
            rows = np.array([i for i in rows if str(columns[n][i]) == q[n.lower()]], dtype=int)
        part = rows[offset:offset + limit]
        at = f"{root}/collections/{quote(key)}/items"
        links = [link(at, "self", "application/geo+json")]
        if offset + limit < len(rows):
            more = "".join(f"&{quote(k)}={quote(v)}" for k, v in q.items() if k not in ("limit", "offset"))
            links.append(link(f"{at}?limit={limit}&offset={offset + limit}{more}", "next", "application/geo+json"))
        return {"type": "FeatureCollection", "numberMatched": len(rows), "numberReturned": len(part), "features": [feature(i) for i in part], "links": links}

    def features(self, key):
        with self._drawing:
            if key not in self._features:
                twin = self.layers[key].snapshot()
                twin._cache = {}
                arr, tree, _ = twin.geoms(core.parse_crs(4326))
                self._features[key] = arr, tree, {str(f): webmap.plain(twin.gdf[f]) for f in twin.fields}
            return self._features[key]
