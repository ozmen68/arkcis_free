"""PostGIS bağlantısı, çok kullanıcılı düzenleme ve sürümler.

Kayıtta yalnızca değişen alanlar gönderilir ve veritabanındaki değer, katman açıldığındaki değerle
karşılaştırılır. Başka biri aynı alanı değiştirmişse çakışma bildirilir; farklı alanlar kendiliğinden birleşir.
Sürüm, aynı değişiklik kayıtlarının ana tabloya uygulanmadan ayrı saklanmış halidir.
"""
import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import geopandas as gpd
import numpy as np
import pandas as pd
import psycopg
import shapely
from psycopg import sql
from pyproj import CRS

from .core import Layer, PaftaError
from .rowsave import difference

INTS, FLOATS = ("int2", "int4", "int8"), ("float4", "float8", "numeric")
DATES = ("date", "timestamp", "timestamptz")
TEXTS = ("text", "varchar", "bpchar", "uuid", "citext", "name")
EDITABLE = (*INTS, *FLOATS, *DATES, *TEXTS, "bool")
PASSWORDS = {}  # yalnızca bellekte tutulur, projeye yazılmaz


@dataclass(frozen=True)
class Server:
    host: str
    port: int
    database: str
    user: str
    sslmode: str = "prefer"

    def __str__(self):
        return f"{self.user}@{self.host}:{self.port}/{self.database}"


@dataclass
class Source:
    """Bir katmanın PostGIS'teki yeri ve açıldığı andaki hali."""
    server: Server
    schema: str
    table: str
    geom: str
    key: str = ""
    version: str = ""
    types: dict = field(default_factory=dict)
    gtype: str = ""
    srid: int = 0
    dims: int = 2
    auto_key: bool = False
    base: object = None      # Layer: karşılaştırma için ilk hal

    def spec(self):
        s = self.server
        return {"host": s.host, "port": s.port, "database": s.database, "user": s.user, "sslmode": s.sslmode,
                "schema": self.schema, "table": self.table, "geom": self.geom, "version": self.version}

    @property
    def full(self):
        return sql.Identifier(self.schema, self.table)


class Conflict(PaftaError):
    """Başka bir kullanıcının değişikliğiyle çakışma."""

    def __init__(self, rows):
        self.rows = rows
        head = "\n".join(f"• Kayıt {r['key']}: {r['text']}" for r in rows[:8])
        more = f"\n… ve {len(rows) - 8} kayıt daha" if len(rows) > 8 else ""
        super().__init__(f"{len(rows)} kayıtta başka bir kullanıcının değişikliğiyle çakışma var:\n{head}{more}")


@contextmanager
def connect(server):
    try:
        con = psycopg.connect(host=server.host, port=server.port, dbname=server.database, user=server.user,
                              password=PASSWORDS.get(server), sslmode=server.sslmode, connect_timeout=8,
                              application_name="Pafta")
    except psycopg.Error as exc:
        raise PaftaError(f"Veritabanına bağlanılamadı: {server}\n{exc}") from exc
    try:
        with con:  # hata olursa bütün işlem geri alınır
            yield con
    except psycopg.Error as exc:
        detail = exc.diag.message_primary if exc.diag and exc.diag.message_primary else str(exc)
        raise PaftaError(f"Veritabanı işlemi reddetti; hiçbir değişiklik yazılmadı.\n{detail}") from exc
    finally:
        con.close()


def tables(server):
    """[(şema, tablo, geometri sütunu, tür)]"""
    with connect(server) as con:
        if not con.execute("select 1 from pg_extension where extname='postgis'").fetchone():
            raise PaftaError("Bu veritabanında PostGIS eklentisi kurulu değil.")
        return con.execute("select f_table_schema, f_table_name, f_geometry_column, type from geometry_columns "
                           "where has_table_privilege(format('%I.%I', f_table_schema, f_table_name), 'select') "
                           "order by 1, 2, 3").fetchall()


def _describe(con, src):
    row = con.execute("select type, srid, coord_dimension from geometry_columns where f_table_schema=%s and "
                      "f_table_name=%s and f_geometry_column=%s", (src.schema, src.table, src.geom)).fetchone()
    if not row:
        raise PaftaError(f"{src.schema}.{src.table} tablosu bulunamadı.")
    cols = con.execute("select a.attname, t.typname, a.atthasdef or a.attidentity <> '' from pg_attribute a "
                       "join pg_type t on t.oid=a.atttypid where a.attrelid=format('%%I.%%I',%s::text,%s::text)::regclass "
                       "and a.attnum>0 and not a.attisdropped order by a.attnum", (src.schema, src.table)).fetchall()
    keys = con.execute("select a.attname, t.typname from pg_index i join pg_attribute a on a.attrelid=i.indrelid and "
                       "a.attnum=any(i.indkey) join pg_type t on t.oid=a.atttypid where i.indisprimary and "
                       "i.indrelid=format('%%I.%%I',%s::text,%s::text)::regclass", (src.schema, src.table)).fetchall()
    key = keys[0][0] if len(keys) == 1 and keys[0][1] in INTS else ""
    return replace(src, gtype=row[0], srid=row[1], dims=row[2], key=key,
                   types={n: t for n, t, _ in cols if n != src.geom and t not in ("geometry", "geography", "raster")},
                   auto_key=any(n == key and d for n, _, d in cols))


def _curved(src):
    return any(w in src.gtype for w in ("CURVE", "SURFACE", "CIRCULAR", "TIN", "TRIANGLE"))


def _select(src, where=sql.SQL("")):
    geom = sql.Identifier(src.geom)
    if _curved(src):
        geom = sql.SQL("ST_CurveToLine({})").format(geom)
    cols = [sql.Identifier(c) if t in EDITABLE and t not in ("numeric", "uuid", *DATES)
            else sql.SQL("{}::float8").format(sql.Identifier(c)) if t == "numeric"
            else sql.SQL("{}::text").format(sql.Identifier(c)) for c, t in src.types.items()]
    return sql.SQL("select {}, ST_AsEWKB({}) from {} {}").format(sql.SQL(", ").join(cols), geom, src.full, where)


def _frame(src, rows):
    data, columns = {}, list(zip(*rows)) if rows else [()] * (len(src.types) + 1)
    for (name, kind), values in zip(src.types.items(), columns):
        if kind in INTS:
            data[name] = pd.array(values, "Int64")
        elif kind in FLOATS:
            data[name] = pd.Series(values, dtype="float64")
        elif kind == "bool":
            data[name] = pd.array(values, "boolean")
        elif kind in DATES:
            data[name] = pd.to_datetime(pd.Series(values, dtype="object"), errors="coerce", format="ISO8601",
                                        utc=kind == "timestamptz").astype(
                "datetime64[us, UTC]" if kind == "timestamptz" else "datetime64[us]")
        else:
            data[name] = pd.Series(values, dtype="str")
    raw = [None if g is None else bytes(g) for g in columns[-1]]
    geoms = np.array(shapely.from_wkb(np.array(raw, object)), object).reshape(-1) if raw else []
    crs = CRS.from_epsg(src.srid) if src.srid else None
    name = src.geom
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries(geoms, crs=crs), crs=crs).rename_geometry(name)


def _base_type(gtype):
    for word, kind in (("POINT", "Point"), ("LINE", "LineString"), ("POLYGON", "Polygon"), ("SURFACE", "Polygon"),
                       ("CURVE", "LineString")):
        if word in gtype:
            return kind
    return None


def open_layer(server, schema, table, geom, version="", limit=500_000):
    src = Source(server, schema, table, geom, version=version)
    with connect(server) as con:
        src = _describe(con, src)
        rows = con.execute(_select(src, sql.SQL("limit {}").format(limit + 1))).fetchall()
        if len(rows) > limit:
            raise PaftaError(f"Tabloda {limit:,} kayıttan fazlası var. Önce veritabanında bir görünüm (view) ile daralt."
                             .replace(",", "."))
        gdf = _frame(src, rows)
        deltas = _deltas(con, src) if version else []
    layer = Layer(f"{table} [{version}]" if version else table, gdf, geom_type=_base_type(src.gtype))
    _attach(layer, src, gdf, deltas)
    return layer


def server_of(spec):
    return Server(*(spec[k] for k in ("host", "port", "database", "user", "sslmode")))


def from_spec(spec):
    return open_layer(server_of(spec), spec["schema"], spec["table"], spec["geom"], spec.get("version", ""))


def _attach(layer, src, gdf, deltas=()):
    fids = gdf[src.key].to_numpy("int64") if src.key else None
    if deltas:
        gdf, fids = _replay(src, gdf, fids, deltas)
    selected = layer.selected if layer.gdf is not None and len(layer.selected) == len(gdf) else None
    layer.set_data(gdf)
    if selected is not None:
        layer.selected = selected
    layer.fids = fids
    base = Layer(src.table, gdf)
    base.fids = fids
    layer.source, layer.dirty = replace(src, base=base), False


# --- değişiklik kayıtları ----------------------------------------------------
def _plain(value):
    """JSON'a yazılabilen ve karşılaştırılabilen değer."""
    if value is None or value is pd.NA or value is pd.NaT or value != value:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value


def _hex(geom, srid):
    if geom is None or geom.is_empty:
        return None
    return shapely.to_wkb(shapely.set_srid(geom, srid), hex=True, include_srid=bool(srid))


def _record(src, gdf, row, columns):
    out = {c: _plain(gdf[c].iat[row]) for c in columns if c != src.geom}
    if src.geom in columns:
        out[src.geom] = _hex(gdf.geometry.iat[row], src.srid)
    return out


def changes(layer):
    """[{op, key, new, old}] listesi; op: update, insert, delete"""
    src = layer.source
    if not src.key:
        raise PaftaError("Tabloda tek sütunlu tamsayı birincil anahtar yok; bu katman yalnızca okunabilir.")
    if layer.fids is None or len(layer.fids) != len(layer.gdf):
        raise PaftaError("Kayıtların veritabanındaki karşılığı bilinmiyor. Dışa aktar'ı kullan.")
    if (layer.gdf.crs is None) != (src.base.gdf.crs is None) or layer.gdf.crs is not None and layer.gdf.crs != src.base.gdf.crs:
        raise PaftaError("Koordinat sistemi değişmiş; veritabanında değiştirilemez.")
    p = difference(src.base, layer)
    if p.new_fields or p.dropped:
        raise PaftaError("Alan ekleme ve silme veritabanına yazılmaz. Bunun için “PostGIS'e yükle” ile yeni tablo oluştur.")
    locked = [c for c in p.fields if src.types[c] not in EDITABLE]
    if locked:
        raise PaftaError(f"{', '.join(locked)} alanının türü düzenlenemiyor.")
    if src.key in p.fields:
        raise PaftaError(f"{src.key} birincil anahtar; değiştirilemez.")
    if (len(p.geometry) or len(p.added)) and (_curved(src) or src.dims == 4 or src.gtype.endswith("M")):
        raise PaftaError("Tabloda eğri ya da M değeri var; geometri değişikliği yazılamaz.")
    base = src.base
    where = {int(f): i for i, f in enumerate(base.fids)}
    touched = {}
    for c, rows in p.fields.items():
        for r in rows:
            touched.setdefault(int(r), []).append(c)
    for r in p.geometry:
        touched.setdefault(int(r), []).append(src.geom)
    out = []
    every = [c for c, t in src.types.items() if t in EDITABLE] + [src.geom]
    for r, cols in sorted(touched.items()):
        key = int(layer.fids[r])
        out.append({"op": "update", "key": key, "new": _record(src, layer.gdf, r, cols),
                    "old": _record(src, base.gdf, where[key], cols)})
    for f in p.deleted:
        out.append({"op": "delete", "key": int(f), "new": {}, "old": _record(src, base.gdf, where[int(f)], every)})
    for r in p.added:
        new = _record(src, layer.gdf, r, [c for c in every if c != src.key or not src.auto_key])
        out.append({"op": "insert", "key": None, "new": new, "old": {}})
    return out


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and np.isclose(a, b, rtol=1e-12, atol=0) or a == b
    return a == b


def _apply(con, src, todo, resolve=None):
    """Değişiklikleri ana tabloya uygular. `resolve`: None çakışmada durur, "mine" ya da "theirs".

    (yazılan, başkasınınki korunan) sayısını döndürür."""
    keys = [c["key"] for c in todo if c["key"] is not None]
    now = {}
    if keys:
        rows = con.execute(_select(src, sql.SQL("where {} = any(%s) order by {} for update").format(
            sql.Identifier(src.key), sql.Identifier(src.key))), (keys,)).fetchall()
        frame = _frame(src, rows)
        every = [c for c, t in src.types.items() if t in EDITABLE] + [src.geom]
        now = {int(k): _record(src, frame, i, every) for i, k in enumerate(frame[src.key])}
    clashes, skip = [], set()
    for n, c in enumerate(todo):
        if c["op"] == "insert":
            continue
        cur = now.get(c["key"])
        if cur is None:
            if c["op"] == "delete":
                skip.add(n)  # ikimiz de silmişiz
            else:
                clashes.append({"n": n, "key": c["key"], "text": "başkası silmiş", "gone": True, "cols": []})
            continue
        cols = [f for f, old in c["old"].items() if not _same(cur[f], old)
                and (c["op"] == "delete" or not _same(cur[f], c["new"][f]))]
        if cols:
            shown = ", ".join("geometri" if f == src.geom else f for f in cols)
            clashes.append({"n": n, "key": c["key"], "text": f"{shown} değişmiş", "gone": False, "cols": cols})
    if clashes and resolve is None:
        raise Conflict(clashes)
    kept = 0
    by_n = {c["n"]: c for c in clashes}
    done = 0
    for n, c in enumerate(todo):
        if n in skip:
            continue
        new, clash = dict(c["new"]), by_n.get(n)
        if clash and resolve == "theirs":
            kept += 1
            if c["op"] == "delete" or clash["gone"]:
                continue
            new = {f: v for f, v in new.items() if f not in clash["cols"]}
        if clash and clash["gone"]:  # benimki kalsın: silinen kaydı değişikliğimle geri getir
            new = {**c.get("full", {}), **new}
            new[src.key] = c["key"]
            _insert(con, src, new, keep_key=True)
        elif c["op"] == "delete":
            con.execute(sql.SQL("delete from {} where {} = %s").format(src.full, sql.Identifier(src.key)), (c["key"],))
        elif c["op"] == "insert":
            _insert(con, src, new)
        elif new:
            sets = sql.SQL(", ").join(sql.SQL("{} = {}").format(sql.Identifier(f), _place(src, f)) for f in new)
            con.execute(sql.SQL("update {} set {} where {} = %s").format(src.full, sets, sql.Identifier(src.key)),
                        (*new.values(), c["key"]))
        else:
            continue
        done += 1
    return done, kept


def _place(src, column):
    if column != src.geom:
        return sql.SQL("%s::" + src.types[column])
    return sql.SQL("ST_Multi(ST_GeomFromEWKB(decode(%s,'hex')))" if src.gtype.startswith("MULTI")
                   else "ST_GeomFromEWKB(decode(%s,'hex'))")


def _insert(con, src, new, keep_key=False):
    if src.key in new and new[src.key] is None:
        del new[src.key]
    if not src.auto_key and not keep_key:  # anahtarı veritabanı vermiyorsa sıradaki numara
        con.execute(sql.SQL("lock table {} in share row exclusive mode").format(src.full))
        new[src.key] = con.execute(sql.SQL("select coalesce(max({}),0)+1 from {}").format(
            sql.Identifier(src.key), src.full)).fetchone()[0]
    con.execute(sql.SQL("insert into {} ({}) {} values ({})").format(
        src.full, sql.SQL(", ").join(map(sql.Identifier, new)),
        sql.SQL("overriding system value" if keep_key else ""),
        sql.SQL(", ").join(_place(src, f) for f in new)), tuple(new.values()))


def save(layer, resolve=None):
    """Değişiklikleri veritabanına (ya da katmanın sürümüne) yazar ve katmanı yeniler."""
    src = layer.source
    todo = changes(layer)
    where = {int(f): i for i, f in enumerate(src.base.fids)}
    every = [c for c, t in src.types.items() if t in EDITABLE] + [src.geom]
    for c in todo:
        if c["op"] == "update":
            c["full"] = _record(src, src.base.gdf, where[c["key"]], every)
    with connect(src.server) as con:
        if src.version:
            result = _store(con, src, todo), 0
        else:
            result = _apply(con, src, todo, resolve)
    refresh(layer)
    return result


def refresh(layer):
    src = layer.source
    with connect(src.server) as con:
        new = _describe(con, replace(src, base=None))
        gdf = _frame(new, con.execute(_select(new)).fetchall())
        deltas = _deltas(con, new) if src.version else []
    _attach(layer, new, gdf, deltas)


# --- sürümler -----------------------------------------------------------------
def _setup(con):
    con.execute("create schema if not exists pafta")
    con.execute("create table if not exists pafta.surum (ad text primary key, aciklama text not null default '', "
                "olusturan text not null default current_user, zaman timestamptz not null default now())")
    con.execute("create table if not exists pafta.degisiklik (id bigint generated always as identity primary key, "
                "surum text not null references pafta.surum(ad) on delete cascade on update cascade, "
                "tablo text not null, kayit jsonb not null, yapan text not null default current_user, "
                "zaman timestamptz not null default now())")
    con.execute("create index if not exists degisiklik_surum on pafta.degisiklik (surum, tablo, id)")


def _has_versions(con):
    return con.execute("select to_regclass('pafta.surum') is not null").fetchone()[0]


def versions(server):
    """[(ad, açıklama, oluşturan, bekleyen değişiklik)]"""
    with connect(server) as con:
        if not _has_versions(con):
            return []
        return con.execute("select s.ad, s.aciklama, s.olusturan, (select count(*) from pafta.degisiklik d where "
                           "d.surum=s.ad) from pafta.surum s order by s.zaman").fetchall()


def create_version(server, name, description=""):
    if not name.strip():
        raise PaftaError("Sürüme bir ad ver.")
    with connect(server) as con:
        _setup(con)
        if con.execute("select 1 from pafta.surum where ad=%s", (name.strip(),)).fetchone():
            raise PaftaError(f"“{name}” adında bir sürüm zaten var.")
        con.execute("insert into pafta.surum (ad, aciklama) values (%s, %s)", (name.strip(), description.strip()))


def delete_version(server, name):
    with connect(server) as con:
        con.execute("delete from pafta.surum where ad=%s", (name,))


def _table_id(src):
    return json.dumps([src.schema, src.table, src.geom], ensure_ascii=False)


def _deltas(con, src):
    if not _has_versions(con) or not con.execute("select 1 from pafta.surum where ad=%s", (src.version,)).fetchone():
        raise PaftaError(f"“{src.version}” sürümü bulunamadı.")
    return [r[0] for r in con.execute("select kayit from pafta.degisiklik where surum=%s and tablo=%s order by id",
                                      (src.version, _table_id(src)))]


def _squash(deltas):
    """Aynı kayda ait ardışık değişiklikleri teke indirir; ilk eski değer korunur."""
    out, where = [], {}
    for d in deltas:
        key = d["key"]
        prev = where.get(key) if key is not None else None
        if prev is None:
            out.append({**d, "new": dict(d["new"]), "old": dict(d["old"])})
            where[key] = out[-1]
        elif d["op"] == "update":
            prev["new"].update(d["new"])
            for f, v in d["old"].items():
                if prev["op"] == "update":
                    prev["old"].setdefault(f, v)
        elif prev["op"] == "insert":
            out.remove(prev)
            del where[key]
        else:
            prev["old"] = {**d["old"], **prev["old"]}
            prev["op"], prev["new"] = "delete", {}
    return [d for d in out if d["op"] != "update" or d["new"]]


def _store(con, src, todo):
    """Sürüme yazar. Aynı sürümde başkası aynı alanı değiştirdiyse çakışma bildirir."""
    con.execute("select 1 from pafta.surum where ad=%s for update", (src.version,))
    current = {d["key"]: d for d in _squash(_deltas(con, src))}
    clashes = []
    for n, c in enumerate(todo):
        d = current.get(c["key"]) if c["key"] is not None else None
        if d is None:
            if c["key"] is not None and c["key"] < 0:
                clashes.append({"n": n, "key": c["key"], "text": "başkası silmiş", "gone": True, "cols": []})
        elif d["op"] == "delete" and c["op"] != "delete":
            clashes.append({"n": n, "key": c["key"], "text": "başkası silmiş", "gone": True, "cols": []})
        elif d["op"] != "delete":
            cols = [f for f, old in c["old"].items() if f in d["new"] and not _same(d["new"][f], old)
                    and not _same(d["new"][f], c["new"].get(f))]
            if cols:
                clashes.append({"n": n, "key": c["key"], "text": f"{', '.join(cols)} değişmiş", "gone": False, "cols": cols})
    if clashes:
        raise Conflict(clashes)
    low = min([-1] + [k for k in current if k is not None])
    for c in todo:
        if c["op"] == "insert":
            low -= 1  # sürümdeki yeni kayıtlar aktarılana kadar eksi numara taşır; -1 henüz kaydedilmemiş demektir
            c["key"] = low
        con.execute("insert into pafta.degisiklik (surum, tablo, kayit) values (%s, %s, %s)",
                    (src.version, _table_id(src), json.dumps(c, ensure_ascii=False)))
    return len(todo)


def _replay(src, gdf, fids, deltas):
    """Sürümdeki değişiklikleri ana tablonun güncel halinin üzerine uygular."""
    records = {int(k): None for k in fids}
    frame = gdf.copy()
    where = {int(k): i for i, k in enumerate(fids)}
    columns = {c: frame[c].astype(object).tolist() for c in frame.columns if c != src.geom}
    geoms, keys = list(frame.geometry), list(map(int, fids))
    gone = set()

    def value(c, v):
        if c == src.geom:
            return None if v is None else shapely.from_wkb(v)
        return pd.Timestamp(v) if v is not None and src.types[c] in DATES else v

    for d in _squash(deltas):
        key = d["key"]
        if d["op"] == "delete":
            if key in where:
                gone.add(where[key])
            continue
        if d["op"] == "insert" or key not in where:
            full = {**d.get("full", {}), **d["new"], src.key: key}
            for c in columns:
                columns[c].append(value(c, full.get(c)))
            geoms.append(value(src.geom, full.get(src.geom)))
            keys.append(key)
            continue
        i = where[key]
        for c, v in d["new"].items():
            if c == src.geom:
                geoms[i] = value(c, v)
            else:
                columns[c][i] = value(c, v)
    keep = [i for i in range(len(keys)) if i not in gone]
    del records
    data = {c: pd.Series([v[i] for i in keep], dtype=gdf[c].dtype) for c, v in columns.items()}
    out = gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([geoms[i] for i in keep], crs=gdf.crs), crs=gdf.crs)
    return out.rename_geometry(src.geom), np.array([keys[i] for i in keep], "int64")


def post_version(server, name, resolve=None):
    """Sürümdeki tüm tabloların değişikliklerini tek işlemde ana tablolara aktarır ve sürümü boşaltır."""
    with connect(server) as con:
        if not _has_versions(con) or not con.execute("select 1 from pafta.surum where ad=%s for update", (name,)).fetchone():
            raise PaftaError(f"“{name}” sürümü bulunamadı.")
        done = kept = 0
        clashes = []
        for (tid,) in con.execute("select distinct tablo from pafta.degisiklik where surum=%s order by 1", (name,)).fetchall():
            src = _describe(con, Source(server, *json.loads(tid), version=name))
            todo = _squash(_deltas(con, src))
            for c in todo:
                if c["op"] == "insert":
                    c["key"] = None
                    if src.auto_key:
                        c["new"].pop(src.key, None)
            try:
                a, b = _apply(con, src, todo, resolve)
                done, kept = done + a, kept + b
            except Conflict as exc:
                clashes += [{**r, "text": f"{src.table}: {r['text']}"} for r in exc.rows]
        if clashes:
            raise Conflict(clashes)
        con.execute("delete from pafta.degisiklik where surum=%s", (name,))
        return done, kept


# --- yükleme -------------------------------------------------------------------
def upload(server, layer, schema, table):
    """Katmanı yeni bir tabloya yükler; birincil anahtar ve mekânsal dizin oluşturur."""
    gdf = layer.gdf
    crs = gdf.crs
    srid = crs.to_epsg() if crs is not None else 0
    if crs is not None and not srid:
        raise PaftaError("Koordinat sisteminin EPSG kodu yok. Önce katmanı bilinen bir sisteme dönüştür.")
    if not table.strip():
        raise PaftaError("Tabloya bir ad ver.")
    names = {}
    for c in layer.fields:
        base = str(c)[:60] if str(c).lower() not in ("pafta_id", "geom") else f"{c}_"
        names[c] = base
    kinds = {}
    for c in layer.fields:
        t = gdf[c].dtype
        kinds[c] = ("bool" if pd.api.types.is_bool_dtype(t) else "int8" if pd.api.types.is_integer_dtype(t)
                    else "float8" if pd.api.types.is_float_dtype(t)
                    else ("timestamptz" if getattr(t, "tz", None) else "timestamp") if pd.api.types.is_datetime64_any_dtype(t)
                    else "text")
    shapes = {t.replace("Multi", "") for t in gdf.geom_type.dropna().unique()}
    multi = gdf.geom_type.astype(str).str.startswith("Multi").any()
    one = next(iter(shapes)) if len(shapes) == 1 else layer.geom_type if not shapes else None
    gtype = ("Multi" if multi else "") + one if one else "Geometry"
    three = bool(gdf.geometry.has_z.any())
    target = sql.Identifier(schema, table.strip())
    with connect(server) as con:
        if con.execute("select to_regclass(format('%%I.%%I',%s::text,%s::text)) is not null", (schema, table.strip())).fetchone()[0]:
            raise PaftaError(f"{schema}.{table} tablosu zaten var. Başka bir ad seç.")
        defs = [sql.SQL("pafta_id bigint generated by default as identity primary key")]
        defs += [sql.SQL("{} " + kinds[c]).format(sql.Identifier(names[c])) for c in layer.fields]
        defs.append(sql.SQL(f"geom geometry({gtype}{'Z' if three else ''}, {int(srid)})"))
        con.execute(sql.SQL("create table {} ({})").format(target, sql.SQL(", ").join(defs)))
        values = [[_plain(v) for v in gdf[c].astype(object)] for c in layer.fields]
        geoms = []
        for g in gdf.geometry:
            if g is not None and multi and not g.geom_type.startswith("Multi"):
                g = {"Point": shapely.MultiPoint, "LineString": shapely.MultiLineString,
                     "Polygon": shapely.MultiPolygon}[g.geom_type]([g])
            geoms.append(_hex(shapely.force_3d(g) if three and g is not None else g, srid))
        cols = sql.SQL(", ").join([*(sql.Identifier(names[c]) for c in layer.fields), sql.Identifier("geom")])
        with con.cursor().copy(sql.SQL("copy {} ({}) from stdin").format(target, cols)) as copy:
            for row in zip(*values, geoms):
                copy.write_row(row)
        con.execute(sql.SQL("create index on {} using gist (geom)").format(target))
        con.execute(sql.SQL("analyze {}").format(target))
    return open_layer(server, schema, table.strip(), "geom")
