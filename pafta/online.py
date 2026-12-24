"""Çevrimiçi katmanlar: XYZ, WMS, WMTS ve WFS."""
import atexit
import os
import re
import tempfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.sax.saxutils import escape

import pyogrio
import rasterio

from . import __version__
from .core import Layer, PaftaError, layer_from_source

AGENT = f"Pafta/{__version__} (+https://github.com/ozmen68/arkcis_free)"
OSM = ("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png", 19, "© OpenStreetMap katkıda bulunanlar")
CACHE = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "Pafta" / "karolar"
WORLD = 20037508.342789244
_local = threading.local()


def env():
    return rasterio.Env(GDAL_HTTP_TIMEOUT=20, GDAL_HTTP_CONNECTTIMEOUT=8, GDAL_HTTP_MAX_RETRY=1,
                        GDAL_HTTP_USERAGENT=AGENT)


def dataset(spec):
    """Çevrimiçi kaynağı iş parçacığı başına bir kez açar."""
    cache = _local.__dict__.setdefault("open", {})
    if spec not in cache or cache[spec].closed:
        cache[spec] = rasterio.open(spec)
    return cache[spec]


@atexit.register
def close_datasets():
    """Açık kaynakları yorumlayıcı kapanmadan bırakır; aksi halde kapanışta hata oluşur."""
    for src in _local.__dict__.pop("open", {}).values():
        src.close()


def _check(url):
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise PaftaError("Adres http:// ya da https:// ile başlamalı.")
    return url.strip()


def _cache_xml():
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE
    except OSError:
        path = Path(tempfile.gettempdir()) / "pafta_karolar"
    return f"<Cache><Path>{escape(str(path))}</Path><MaxSize>536870912</MaxSize></Cache>"


def _wrap(service, window, crs, extra=""):
    return (f"<GDAL_WMS>{service}{window}<Projection>{crs}</Projection><BlockSizeX>256</BlockSizeX>"
            f"<BlockSizeY>256</BlockSizeY><BandsCount>{4 if 'png' in extra else 3}</BandsCount>"
            f"<MaxConnections>2</MaxConnections><Timeout>20</Timeout><UserAgent>{escape(AGENT)}</UserAgent>"
            f"<ZeroBlockHttpCodes>204,403,404</ZeroBlockHttpCodes>"
            f"<ZeroBlockOnServerException>true</ZeroBlockOnServerException>{_cache_xml()}</GDAL_WMS>")


def xyz(name, url, zmax=19, attribution=""):
    url = _check(url)
    if not all(k in url for k in ("{z}", "{x}", "{y}")):
        raise PaftaError("Adreste {z}, {x} ve {y} bulunmalı. Örnek: https://sunucu/{z}/{x}/{y}.png")
    server = escape(url.replace("{z}", "${z}").replace("{x}", "${x}").replace("{y}", "${y}"))
    window = (f"<DataWindow><UpperLeftX>-{WORLD}</UpperLeftX><UpperLeftY>{WORLD}</UpperLeftY><LowerRightX>{WORLD}"
              f"</LowerRightX><LowerRightY>-{WORLD}</LowerRightY><TileLevel>{int(zmax)}</TileLevel><TileCountX>1"
              "</TileCountX><TileCountY>1</TileCountY><YOrigin>top</YOrigin></DataWindow>")
    spec = _wrap(f'<Service name="TMS"><ServerUrl>{server}</ServerUrl></Service>', window, "EPSG:3857")
    return Layer(name, raster=spec, online=True, attribution=attribution)


def _fetch(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read(20_000_000)
    except Exception as exc:
        raise PaftaError(f"Sunucuya ulaşılamadı.\n{exc}") from exc


def _query(url, drop=(), **params):
    p = urlsplit(_check(url))
    lower = {k.lower() for k in params} | set(drop)
    keep = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k.lower() not in lower]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(keep + list(params.items())), ""))


def wms_layers(url):
    """[(ad, başlık, crs kodları, biçimler)]"""
    raw = _fetch(_query(url, service="WMS", request="GetCapabilities", version="1.1.1"))
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise PaftaError("Sunucunun yanıtı bir WMS tanımı değil.") from exc
    for el in root.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    formats = [f.text for f in root.findall(".//GetMap/Format") if f.text]
    out = []

    def walk(node, codes):
        codes = codes | {c.upper() for el in node if el.tag in ("SRS", "CRS") and el.text for c in el.text.split()}
        name = node.findtext("Name")
        if name:
            out.append((name, node.findtext("Title") or name, codes, formats))
        for child in node.findall("Layer"):
            walk(child, codes)
    for top in root.findall(".//Capability/Layer"):
        walk(top, set())
    if not out:
        raise PaftaError("Sunucuda WMS katmanı bulunamadı.")
    return out


def wms(url, entry):
    name, title, codes, formats = entry
    crs = next((c for c in ("EPSG:3857", "EPSG:900913", "EPSG:4326") if c in codes), None)
    if crs is None:
        raise PaftaError("Bu katman EPSG:3857 ya da EPSG:4326 desteklemiyor.")
    fmt = next((f for f in ("image/png", "image/jpeg") if f in formats), "image/png")
    base = _query(url, drop=("service", "request", "version", "layers", "styles", "srs", "crs", "format", "bbox",
                             "width", "height", "transparent"))
    base += "&" if "?" in base else "?"
    b = (-180, 90, 180, -90) if crs == "EPSG:4326" else (-WORLD, WORLD, WORLD, -WORLD)
    size = (2**27, 2**26) if crs == "EPSG:4326" else (2**27, 2**27)
    window = (f"<DataWindow><UpperLeftX>{b[0]}</UpperLeftX><UpperLeftY>{b[1]}</UpperLeftY><LowerRightX>{b[2]}"
              f"</LowerRightX><LowerRightY>{b[3]}</LowerRightY><SizeX>{size[0]}</SizeX><SizeY>{size[1]}</SizeY></DataWindow>")
    service = (f'<Service name="WMS"><Version>1.1.1</Version><ServerUrl>{escape(base)}</ServerUrl><SRS>{crs}</SRS>'
               f"<ImageFormat>{fmt}</ImageFormat><Layers>{escape(name)}</Layers><Styles></Styles>"
               f"<Transparent>{'TRUE' if fmt == 'image/png' else 'FALSE'}</Transparent></Service>")
    spec = _wrap(service, window, "EPSG:3857" if crs != "EPSG:4326" else crs, fmt)
    return Layer(title, raster=spec, online=True, attribution=urlsplit(url).netloc)


def wmts_layers(url):
    """[(gdal adresi, başlık)]"""
    try:
        with env(), rasterio.open(f"WMTS:{_check(url)}") as src:
            subs, tags = src.subdatasets, src.tags(ns="SUBDATASETS")
            if not subs:
                return [(f"WMTS:{_check(url)}", src.tags().get("TITLE") or urlsplit(url).netloc)]
    except rasterio.errors.RasterioError as exc:
        raise PaftaError(f"WMTS okunamadı.\n{exc}") from exc
    titles = {v: tags.get(re.sub("_NAME$", "_DESC", k), v) for k, v in tags.items() if k.endswith("_NAME")}
    return [(s, titles.get(s, s)) for s in subs]


def wmts(entry, url):
    return Layer(entry[1], raster=entry[0], online=True, attribution=urlsplit(url).netloc)


def wfs_layers(url):
    try:
        return [(str(n), str(n)) for n, _ in pyogrio.list_layers(f"WFS:{_check(url)}")]
    except PaftaError:
        raise
    except Exception as exc:
        raise PaftaError(f"WFS okunamadı.\n{exc}") from exc


def wfs(url, name, limit=20000):
    """Nesneleri indirip bellekte düzenlenebilir katman yapar."""
    try:
        layer = layer_from_source(f"WFS:{_check(url)}", name.split(":")[-1], layer=name, max_features=limit)
    except Exception as exc:
        raise PaftaError(f"WFS katmanı indirilemedi.\n{exc}") from exc
    layer.dirty = True
    return layer

