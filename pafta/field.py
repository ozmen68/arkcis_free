"""Telefonla sahada veri toplama: yerel ağda şifreli bir form sayfası açar, gelen kayıtları katmana ekler.

Tarayıcılar konumu yalnızca şifreli (https) sayfaya verir. Sertifika bu bilgisayarda üretilir; telefon ilk açılışta uyarır.
Sayfanın adresi rastgele bir anahtar taşır; adresi bilmeyen formu göremez, kayıt gönderemez."""
import base64
import binascii
import hashlib
import io
import ipaddress
import json
import math
import os
import re
import secrets
import ssl
import threading
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from PIL import Image

from . import core, edit
from .core import Layer, PaftaError
from .photos import FIELD
from .server import Site, addresses

PAGE = Path(__file__).with_name("field.html")
LIMIT, MOST = 12_000_000, 20_000
KINDS = {"metin": "text", "sayı": "number", "tarih": "date", "evet/hayır": "check"}
OWN = ["tarih", "doğruluk_m", "yükseklik", FIELD]


# --- form
def parse(text):
    """“ad, adet: sayı, durum: iyi/orta/kötü” -> form alanları"""
    out = []
    for part in re.split(r"[,\n;]", text):
        name, _, kind = (p.strip() for p in part.partition(":"))
        if not name:
            continue
        if name.lower() in [f["name"].lower() for f in out] or name in OWN or name == "geometry":
            raise PaftaError(f"“{name}” alanı iki kez yazılmış ya da programın kendi alanıyla aynı.")
        if kind.lower() in KINDS or not kind:
            out.append({"name": name, "kind": KINDS.get(kind.lower(), "text")})
            continue
        picks = [c.strip() for c in kind.split("/") if c.strip()]
        if len(picks) < 2:
            raise PaftaError(f"“{kind}” türü anlaşılmadı. Türler: {', '.join(KINDS)}; seçenekler için iyi/orta/kötü biçiminde yaz.")
        out.append({"name": name, "kind": "choice", "choices": [[c, c] for c in picks]})
    if not out:
        raise PaftaError("En az bir alan yaz.")
    return out


def new_layer(name, fields, crs):
    kind = {"number": "float64", "check": "boolean", "date": "datetime64[ms]"}
    cols = {f["name"]: pd.Series([], dtype=kind.get(f["kind"], "object")) for f in fields}
    cols |= {"tarih": pd.Series([], dtype="datetime64[ms]"), "doğruluk_m": pd.Series([], dtype="float64"), "yükseklik": pd.Series([], dtype="float64"), FIELD: pd.Series([], dtype="object")}
    layer = Layer(name, gpd.GeoDataFrame(cols, geometry=gpd.GeoSeries([], crs=crs), crs=crs), geom_type="Point")
    layer.color, layer.size = "#c2255c", 9
    return layer


def of_layer(layer):
    """Var olan nokta katmanının alanlarından form; değer listeleri seçenek olur."""
    from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
    out = []
    for c in layer.fields:
        if c in OWN:
            continue
        s = layer.gdf[c]
        rule = layer.rules.domain(c) if layer.rules else None
        codes = getattr(rule, "codes", None)
        if codes:
            out.append({"name": c, "kind": "choice", "choices": [[str(k), str(v)] for k, v in codes.items()]})
        else:
            out.append({"name": c, "kind": "check" if is_bool_dtype(s) else "number" if is_numeric_dtype(s) else "date" if is_datetime64_any_dtype(s) else "text"})
    return out


# --- gelen kayıt
def _record(raw, fields, form):
    """Telefondan gelen metni denetler. Yanlış biçim ValueError verir."""
    r = json.loads(raw)
    key = r["id"]
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
        raise ValueError("kimlik")
    if r["form"] != form:           # telefonda başka bir formdan kalmış kayıt; o form açılınca gelir
        raise ValueError("form")

    def number(v, low, high):
        v = float(v)
        if not (math.isfinite(v) and low <= v <= high):
            raise ValueError("sayı")
        return v
    out = {"id": key, "lat": number(r["lat"], -90, 90), "lon": number(r["lon"], -180, 180), "accuracy": number(r.get("accuracy") or 0, 0, 1e7),
           "altitude": None if r.get("altitude") is None else number(r["altitude"], -1e4, 1e5), "time": datetime.fromisoformat(r["time"]).astimezone().replace(tzinfo=None).isoformat(timespec="seconds")}
    values, given = {}, r["values"]
    for f in fields:
        v = given.get(f["name"])
        if v is None or v == "":
            values[f["name"]] = None
        elif f["kind"] == "number":
            values[f["name"]] = number(v, -1e300, 1e300)
        elif f["kind"] == "check":
            values[f["name"]] = v is True
        elif f["kind"] == "date":
            values[f["name"]] = date.fromisoformat(v).isoformat()
        else:
            v = str(v)[:2000]
            if f["kind"] == "choice" and v not in [c[0] for c in f["choices"]]:
                raise ValueError("seçenek")
            values[f["name"]] = v
    out["values"], photo = values, r.get("photo")
    if photo:
        head, _, body = photo.partition(",")
        if head != "data:image/jpeg;base64":
            raise ValueError("fotoğraf")
        with Image.open(io.BytesIO(base64.b64decode(body, validate=True)), formats=["JPEG"]) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("fotoğraf")
            out["image"] = im.convert("RGB")
    return out


class Collector:
    """Form sayfasını sunar. Her kayıt önce klasördeki dosyaya yazılır, sonra telefona "aldım" denir."""

    def __init__(self, title, fields, folder, port=8443):
        self.title, self.fields, self.folder = title, fields, Path(folder)
        self.lock = threading.Lock()
        self.id = hashlib.sha256(json.dumps([title, fields], ensure_ascii=False).encode()).hexdigest()[:12]
        self.fresh, self.total = [], 0
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PaftaError(f"Klasör açılamadı: {self.folder}\n{exc}") from exc
        self.path = f"/{self._key()}/"
        self.log = self.folder / "gelen_kayitlar.jsonl"
        self.seen = {r["id"] for r in read_log(self.log)} if self.log.exists() else set()
        form = {"id": self.id, "title": title, "fields": fields}
        self.page = PAGE.read_text(encoding="utf-8").replace("/*FORM*/null", json.dumps(form, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", " ").replace("\u2029", " ")).encode()
        me, ip = self, addresses()

        class Handler(BaseHTTPRequestHandler):
            server_version, sys_version, timeout = "Pafta", "", 30

            def setup(self):
                super().setup()
                self.connection.do_handshake()

            def do_GET(self):
                me.reply(self, *(me.page, 200, "text/html; charset=utf-8") if me.known(self.path) else (b"", 404, "text/plain"))

            def do_POST(self):
                me.post(self)

            def log_message(self, *_):
                pass

        class Quiet(Site):
            daemon_threads = True

            def handle_error(self, *_):         # telefon sertifika uyarısında bağlantıyı keser
                pass
        try:
            self.http = Quiet(("0.0.0.0", port), Handler)
        except OSError as exc:
            raise PaftaError(f"{port} numaralı kapı kullanılamıyor. Başka bir numara dene.\n{exc}") from exc
        try:
            self.http.socket = context(ip).wrap_socket(self.http.socket, server_side=True, do_handshake_on_connect=False)
        except Exception:
            self.http.server_close()
            raise
        self.url = f"https://{ip}:{self.http.server_address[1]}{self.path}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def _key(self):
        """Aynı form aynı klasörde yeniden açılınca telefondaki açık sayfa çalışmayı sürdürsün."""
        path = self.folder / "form.json"
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["id"] == self.id and re.fullmatch(r"[\w-]{16}", old["key"]):
                return old["key"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        key = secrets.token_urlsafe(12)
        try:
            path.write_text(json.dumps({"id": self.id, "key": key, "title": self.title, "fields": self.fields}, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            raise PaftaError(f"Klasöre yazılamıyor: {self.folder}\n{exc}") from exc
        return key

    def known(self, path):
        return secrets.compare_digest(path.encode("utf-8", "replace"), self.path.encode())

    def reply(self, h, body, code, kind):
        h.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
                     ("X-Frame-Options", "DENY"), ("Connection", "close")):
            h.send_header(k, v)
        h.end_headers()
        h.wfile.write(body)
        h.close_connection = True

    def post(self, h):
        if not self.known(h.path):
            return self.reply(h, b"", 410 if re.fullmatch(r"/[\w-]{16}/", h.path) else 404, "text/plain")
        try:
            size = int(h.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(h, b"", 411, "text/plain")
        if not 0 < size <= LIMIT:
            return self.reply(h, b"", 413, "text/plain")
        try:
            code = self.take(h.rfile.read(size))
        except (ValueError, KeyError, TypeError, AttributeError, binascii.Error, OverflowError, RecursionError, Image.DecompressionBombError, OSError):
            code = 400
        return self.reply(h, b"", code, "text/plain")

    def take(self, raw):
        r = _record(raw, self.fields, self.id)
        with self.lock:
            if r["id"] in self.seen:            # yanıt telefona ulaşmamış, kayıt ikinci kez gelmiş
                return 200
            if self.total >= MOST:
                return 503
            image = r.pop("image", None)
            r["photo"] = None
            try:
                if image is not None:
                    r["photo"] = f"{r['time'][:19].replace(':', '').replace('-', '').replace('T', '_')}_{r['id'][:8]}.jpg"
                    image.save(self.folder / r["photo"], quality=90)
                with open(self.log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:                     # disk dolu ya da klasör gitmiş: telefon kaydı saklasın
                return 503
            self.seen.add(r["id"])
            self.fresh.append(r)
            self.total += 1
        return 200

    def collect(self):
        with self.lock:
            out, self.fresh = self.fresh, []
        return out

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


def read_log(path):
    """Klasördeki kayıt dosyası; yarım kalmış son satır atlanır."""
    out = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                r["id"], r["lat"], r["lon"], r["values"]
                out.append(r)
            except (ValueError, KeyError, TypeError):
                continue
    except OSError as exc:
        raise PaftaError(f"Kayıt dosyası okunamadı: {path}") from exc
    return out


def add(layer, records, folder):
    """Kayıtları katmana tek adımda ekler; geri alınabilir."""
    if not records:
        return 0
    g = layer.gdf
    spots = gpd.GeoSeries([shapely.Point(r["lon"], r["lat"]) for r in records], crs=4326).to_crs(g.crs)
    rows = []
    for r in records:
        row = {k: v for k, v in r["values"].items() if k in g}
        row |= {k: v for k, v in (("tarih", r["time"]), ("doğruluk_m", r.get("accuracy")), ("yükseklik", r.get("altitude")), (FIELD, str(Path(folder) / r["photo"]) if r.get("photo") else None)) if k in g}
        rows.append(row)
    edit.add_features(layer, list(spots))
    new = layer.gdf
    at = np.arange(len(new) - len(records), len(new))
    for c in {k for r in rows for k in r}:
        values = [r.get(c) for r in rows]
        if new[c].dtype.kind == "M":
            values = pd.to_datetime(pd.Series(values), errors="coerce").astype(new[c].dtype).array
        elif str(new[c].dtype) in ("bool", "boolean"):
            values = pd.array([None if v is None else bool(v) for v in values], dtype="boolean")
        elif new[c].dtype.kind in "iuf" or str(new[c].dtype) in ("Int64", "Int32", "Float64"):
            values = pd.array(pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce"), dtype=new[c].dtype if new[c].dtype.kind == "f" else None)
            if str(new[c].dtype).lower().startswith("int"):
                values = pd.array(np.round(np.asarray(values, "float64")), dtype="Int64")
        new.loc[at, c] = pd.Series(values, index=at)
    return len(records)


# --- sertifika
def store():
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config") / "Pafta" / "saha.pem"


def context(ip):
    """Bu bilgisayarın adresi için kendinden imzalı sertifika. Telefon bir kez onaylasın diye saklanır."""
    path = store()
    if not _valid(path, ip):
        _make(path, ip)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(path)
    return ctx


def _valid(path, ip):
    from cryptography import x509
    try:
        c = x509.load_pem_x509_certificate(path.read_bytes())
        names = c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)
        return ipaddress.ip_address(ip) in names and c.not_valid_after_utc > datetime.now(timezone.utc) + timedelta(days=7)
    except Exception:
        return False


def _make(path, ip):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Pafta saha formu")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True).sign(key, hashes.SHA256()))
    raw = cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(raw)
    except OSError as exc:
        raise PaftaError(f"Sertifika yazılamadı: {path}\n{exc}") from exc


def fingerprint():
    """Telefondaki uyarıda görünen sertifikayla karşılaştırmak için."""
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding
    raw = x509.load_pem_x509_certificate(store().read_bytes()).public_bytes(Encoding.DER)
    return hashlib.sha256(raw).hexdigest()[:16].upper()
