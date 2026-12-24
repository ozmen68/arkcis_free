"""Gerçek bir PostGIS sunucusu ister: PAFTA_PG=host:port:veritabanı:kullanıcı:parola"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from pafta import core, edit, postgis
from test_app import wait, win  # noqa: F401

if not os.environ.get("PAFTA_PG"):
    pytest.skip("PAFTA_PG tanımlı değil", allow_module_level=True)
h, port, db, user, pw = os.environ["PAFTA_PG"].split(":")
SERVER = postgis.Server(h, int(port), db, user)
postgis.PASSWORDS[SERVER] = pw


def run(*q):
    with postgis.connect(SERVER) as con:
        cur = None
        for s in q:
            cur = con.execute(s)
        return cur.fetchall() if cur.description else None


@pytest.fixture
def table():
    run("drop schema if exists dene cascade", "drop schema if exists pafta cascade", "create schema dene",
        """create table dene."Parsel Ü" (id serial primary key, ad text, kat int, alan numeric(10,2), var bool, gun date,
           an timestamptz, uid uuid default gen_random_uuid(), j jsonb, geom geometry(MultiPolygon, 5254))""",
        """insert into dene."Parsel Ü" (ad, kat, alan, var, gun, an, j, geom) select 'p'||i, i, i*1.5, true, '2026-01-05',
           '2026-01-05 10:00+03', '{"a":1}', ST_Multi(ST_MakeEnvelope(500000+i*10, 4400000, 500010+i*10, 4400010, 5254))
           from generate_series(1,4) i""")
    yield lambda version="": postgis.open_layer(SERVER, "dene", "Parsel Ü", "geom", version)


def col(name):
    return [r[0] for r in run(f'select {name} from dene."Parsel Ü" order by id')]


def test_open_and_save(table):
    assert ("dene", "Parsel Ü", "geom", "MULTIPOLYGON") in postgis.tables(SERVER)
    l = table()
    assert l.gdf.crs.to_epsg() == 5254 and l.gdf["ad"].tolist() == ["p1", "p2", "p3", "p4"]
    assert l.gdf["alan"][0] == 1.5 and str(l.gdf["gun"][0])[:10] == "2026-01-05" and l.gdf["an"][0].hour == 7
    assert postgis.changes(l) == []
    l.history = edit.History()
    l.set_value(0, "ad", "Işık")
    l.set_value(1, "kat", "")
    l.set_value(2, "gun", "2027-02-03")
    l.set_value(2, "alan", "7,25")
    edit.set_geometries(l, [3], [box(500000, 4400000, 500005, 4400005)])
    edit.split_features(l, LineString([(500015, 4399990), (500015, 4400020)]))
    l.selected[:] = [False, False, True, *[False] * (len(l.gdf) - 3)]
    edit.delete_selected(l)
    assert postgis.save(l)[0] == 5
    assert not l.dirty and postgis.changes(l) == [] and len(l.gdf) == 4
    again = table()
    assert again.gdf.sort_values("id")["ad"].tolist() == ["Işık", "p2", "p4", "Işık"]
    assert pd.isna(again.gdf.sort_values("id")["kat"].iloc[1])
    assert again.gdf.geometry.area.sum() == pytest.approx(100 + 100 + 25)


def test_merge_and_conflict(table):
    a, b = table(), table()
    a.set_value(0, "ad", "ali")
    postgis.save(a)
    b.set_value(0, "kat", "99")  # aynı kayıt, başka alan: kendiliğinden birleşir
    assert postgis.save(b) == (1, 0)
    assert b.gdf.sort_values("id")["ad"].iloc[0] == "ali" and col("kat")[0] == 99
    a = table()
    b = table()
    row = lambda l, i: int((l.gdf["id"] == i).to_numpy().nonzero()[0][0])
    a.set_value(row(a, 2), "ad", "ali2")
    postgis.save(a)
    b.set_value(row(b, 2), "ad", "veli2")
    b.set_value(row(b, 3), "ad", "veli3")
    with pytest.raises(postgis.Conflict) as e:
        postgis.save(b)
    assert [r["key"] for r in e.value.rows] == [2] and col("ad")[1:3] == ["ali2", "p3"]  # hiçbir şey yazılmadı
    assert b.dirty
    assert postgis.save(b, "theirs") == (1, 1) and col("ad")[1:3] == ["ali2", "veli3"]
    a, b = table(), table()
    a.set_value(row(a, 2), "ad", "x")
    postgis.save(a)
    b.set_value(row(b, 2), "ad", "y")
    postgis.save(b, "mine")
    assert col("ad")[1] == "y"


def test_deleted_by_other(table):
    a, b, c = table(), table(), table()
    a.selected[0] = True
    edit.delete_selected(a)
    postgis.save(a)
    b.set_value(0, "ad", "geri")
    with pytest.raises(postgis.Conflict, match="silmiş"):
        postgis.save(b)
    postgis.save(b, "mine")
    assert col("ad")[0] == "geri" and col("kat")[0] == 1
    c.selected[0] = True
    edit.delete_selected(c)
    with pytest.raises(postgis.Conflict):  # sildiğim kaydı başkası değiştirmiş
        postgis.save(c)


def test_constraint_rolls_back(table):
    run('alter table dene."Parsel Ü" add check (kat < 50)')
    l = table()
    l.set_value(0, "ad", "olmaz")
    l.set_value(1, "kat", "60")
    with pytest.raises(core.PaftaError, match="hiçbir değişiklik"):
        postgis.save(l)
    assert col("ad")[0] == "p1" and l.dirty


def test_versions(table):
    postgis.create_version(SERVER, "Plan A", "deneme")
    v = table("Plan A")
    v.set_value(0, "ad", "sürümde")
    edit.add_features(v, [box(500100, 4400000, 500110, 4400010)])
    v.set_value(4, "ad", "yeni")
    v.selected[:] = [False, True, False, False, False]
    edit.delete_selected(v)
    postgis.save(v)
    assert col("ad") == ["p1", "p2", "p3", "p4"]  # ana tablo değişmedi
    v = table("Plan A")
    assert sorted(v.gdf["ad"]) == ["p3", "p4", "sürümde", "yeni"] and (v.fids < 0).sum() == 1
    new = int((v.fids < 0).nonzero()[0][0])
    v.set_value(new, "kat", "7")
    v.set_value(int((v.gdf["ad"] == "sürümde").to_numpy().nonzero()[0][0]), "ad", "sürümde2")
    postgis.save(v)
    main = table()
    main.set_value(2, "ad", "ana")
    main.set_value(0, "kat", "42")
    postgis.save(main)
    assert postgis.versions(SERVER)[0][0] == "Plan A" and postgis.versions(SERVER)[0][3] == 5
    v = table("Plan A")
    assert "ana" in v.gdf["ad"].tolist()  # ana tablodaki yeni değişiklik sürümde de görünür
    assert postgis.post_version(SERVER, "Plan A") == (3, 0)
    assert col("ad") == ["sürümde2", "ana", "p4", "yeni"] and col("kat") == [42, 3, 4, 7]
    assert postgis.versions(SERVER)[0][3] == 0
    v = table("Plan A")
    v.set_value(0, "ad", "v")
    postgis.save(v)
    main = table()
    main.set_value(0, "ad", "m")
    postgis.save(main)
    with pytest.raises(postgis.Conflict, match="Parsel Ü: ad"):
        postgis.post_version(SERVER, "Plan A")
    assert postgis.versions(SERVER)[0][3] == 1
    assert postgis.post_version(SERVER, "Plan A", "theirs") == (0, 1)
    postgis.delete_version(SERVER, "Plan A")
    with pytest.raises(core.PaftaError):
        table("Plan A")


def test_upload(table):
    g = gpd.GeoDataFrame({"ad": ["Şube", None], "n": pd.array([1, None], "Int64"), "t": pd.to_datetime(["2026-01-01", None])},
                         geometry=[Point(1, 2), None], crs=4326)
    l = postgis.upload(SERVER, core.Layer("x", g), "dene", "Yeni Tablo")
    assert l.gdf["ad"][0] == "Şube" and l.gdf.geometry[0].x == 1 and l.gdf.geometry[1] is None and l.source.key == "pafta_id"
    with pytest.raises(core.PaftaError, match="zaten var"):
        postgis.upload(SERVER, core.Layer("x", g), "dene", "Yeni Tablo")


def test_bad_password():
    s = postgis.Server(h, int(port), db, "olmayan_kisi")
    postgis.PASSWORDS[s] = "yanlis"
    with pytest.raises(core.PaftaError, match="bağlanılamadı") as e:
        postgis.tables(s)
    assert "yanlis" not in str(e.value)


def test_window_and_project(win, table, tmp_path, monkeypatch):
    win.add_layers([table()])
    l, other = win.layers[0], table()
    other.set_value(0, "ad", "onlar")
    postgis.save(other)
    monkeypatch.setattr(win, "confirm", lambda t: True)
    asked = []
    monkeypatch.setattr(win, "ask_conflict", lambda t, only=False: asked.append(t) or "mine")
    l.set_value(0, "ad", "ben")
    win.save_source()
    wait(win)
    wait(win)
    assert len(asked) == 1 and win.errors == [] and not l.dirty and "ben" in col("ad")
    l.color = "#123456"
    win.project_path = str(tmp_path / "p.pafta")
    assert win.save_project()
    assert pw not in (tmp_path / "p.pafta").read_text(encoding="utf-8") and '"password"' not in (tmp_path / "p.pafta").read_text(encoding="utf-8")
    back = core.load_project(tmp_path / "p.pafta")[0][0]
    assert back.source.table == "Parsel Ü" and back.color == "#123456" and not back.dirty
    monkeypatch.delitem(postgis.PASSWORDS, SERVER)
    seen = []
    monkeypatch.setattr(win, "ask_server", lambda s=None: (seen.append(s), postgis.PASSWORDS.__setitem__(SERVER, pw), SERVER)[2])
    win.modified = False
    win.open_project(str(tmp_path / "p.pafta"))
    wait(win)
    assert seen == [SERVER] and [x.name for x in win.layers] == ["Parsel Ü"] and win.errors == []
    win.refresh_postgis()
    wait(win)
    assert win.errors == []
