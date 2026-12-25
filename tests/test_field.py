import base64
import io
import json
import secrets
import ssl
import urllib.error
import urllib.request

import geopandas as gpd
import numpy as np
import pytest
import shapely
from PIL import Image

from pafta import core, field
from pafta.core import Layer, PaftaError
from test_tools3d import wait, win  # noqa: F401

FORM = "ad, adet: sayı, gün: tarih, sağlam: evet/hayır, durum: iyi/kötü"


@pytest.fixture(autouse=True)
def own_certificate(tmp_path, monkeypatch):
    monkeypatch.setattr(field, "store", lambda: tmp_path / "ayar" / "saha.pem")


@pytest.fixture
def site(tmp_path):
    s = field.Collector("Ağaçlar </script>", field.parse(FORM), tmp_path / "saha", 0)
    yield s
    s.stop()


def ask(url, body=None):
    """-> durum kodu, metin. Sertifika adına da bakılır."""
    web = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(field.store()))))
    try:
        with web.open(urllib.request.Request(url, None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()), timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def record(site, shot=False, **more):
    raw = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 120, 30)).save(raw, "JPEG")
    return {"id": secrets.token_hex(16), "form": site.id, "lat": 39.92, "lon": 32.85, "accuracy": 4.2, "altitude": 900, "time": "2026-05-01T08:00:00.000Z",
            "values": {"ad": "çınar", "adet": 3, "gün": "2026-04-30", "sağlam": True, "durum": "iyi"}, "photo": "data:image/jpeg;base64," + base64.b64encode(raw.getvalue()).decode() if shot else None, **more}


def test_records_become_points(site, tmp_path):
    code, page = ask(site.url)
    assert code == 200 and "Ağaçlar \\u003c/script>" in page
    assert ask(site.url, record(site, True))[0] == 200 and ask(site.url, record(site, values={}))[0] == 200
    layer = field.new_layer("Ağaçlar", site.fields, core.parse_crs(5254))
    assert field.add(layer, site.collect(), site.folder) == 2 and not site.collect()
    g = layer.gdf
    r = g.iloc[0]
    assert (r["ad"], r["adet"], str(r["gün"])[:10], bool(r["sağlam"]), r["durum"], r["doğruluk_m"], r["yükseklik"]) == ("çınar", 3, "2026-04-30", True, "iyi", 4.2, 900)
    with Image.open(r["fotoğraf"]) as im:
        assert im.size == (40, 30)
    assert g.to_crs(4326).geometry[0].distance(shapely.Point(32.85, 39.92)) < 1e-7
    assert g.iloc[1][["ad", "adet", "sağlam"]].isna().all()
    core.export(g, tmp_path / "o.gpkg", "a")
    assert len(core.open_vector(tmp_path / "o.gpkg").gdf) == 2


def test_the_same_record_is_taken_once_even_after_a_restart(tmp_path):
    a = field.Collector("Form", field.parse("ad"), tmp_path / "s", 0)
    r = record(a, values={"ad": "x"})
    try:
        assert ask(a.url, r)[0] == ask(a.url, r)[0] == 200 and len(a.collect()) == 1
    finally:
        a.stop()
    b = field.Collector("Form", field.parse("ad"), tmp_path / "s", 0)       # aynı form: telefondaki sayfa geçerli kalır
    try:
        assert b.path == a.path and ask(b.url, r)[0] == 200 and not b.collect()
        assert len(field.read_log(b.log)) == 1
    finally:
        b.stop()
    c = field.Collector("Başka", field.parse("ad"), tmp_path / "s", 0)
    try:
        assert c.path != a.path and ask(c.url.replace(c.path, a.path), r)[0] == 410
        assert ask(c.url, {**r, "id": secrets.token_hex(16)})[0] == 400       # başka formun kaydı yanlış yere yazılmaz
    finally:
        c.stop()


def test_wrong_records_are_refused(site):
    root = site.url.replace(site.path, "/")
    assert ask(root)[0] == 404 and ask(root + "x/")[0] == 404 and ask(root + "../field.py")[0] == 404
    for bad in ({"id": "../../a"}, {"lat": 95}, {"lat": "NaN"}, {"lon": None}, {"values": {"durum": "çok iyi"}}, {"values": {"adet": "üç"}}, {"values": []}, {"time": "dün"},
                {"photo": "data:image/jpeg;base64,AAAA"}, {"photo": "file:///etc/passwd"}):
        assert ask(site.url, record(site, **bad))[0] == 400, bad
    assert ask(site.url, b"[1, 2")[0] == 400 and ask(site.url, b"[" * 100_000)[0] == 400
    assert not site.collect() and not site.log.exists() and [p.name for p in site.folder.iterdir()] == ["form.json"]


def test_form_text():
    f = field.parse("ad, boy: Sayı, tür: çam / meşe")
    assert [x["kind"] for x in f] == ["text", "number", "choice"] and f[2]["choices"] == [["çam", "çam"], ["meşe", "meşe"]]
    for bad in ("", "a, A", "tarih", "a: uzun"):
        with pytest.raises(PaftaError):
            field.parse(bad)


def test_existing_layer_keeps_its_field_types(tmp_path):
    old = Layer("d", gpd.GeoDataFrame({"no": np.array([7], "int32"), "ad": ["a"]}, geometry=[shapely.Point(5e5, 44e5)], crs=5254))
    form = field.of_layer(old)
    assert [f["kind"] for f in form] == ["number", "text"]
    r = {"id": "0" * 32, "lat": 39.7, "lon": 30.0, "accuracy": 3, "altitude": None, "time": "2026-05-01T08:00:00", "photo": None}
    field.add(old, [{**r, "values": {"no": 8.0, "ad": "b"}}, {**r, "values": {"no": None, "ad": None}}], tmp_path)
    assert old.gdf["no"].tolist()[:2] == [7, 8] and old.gdf["no"].isna().tolist() == [False, False, True] and str(old.gdf["no"].dtype).startswith("Int")


def test_window_puts_arrivals_on_the_map(tmp_path, win):  # noqa: F811
    win.open_field()
    w = win.model_windows[-1]
    w.folder.setText(str(tmp_path / "s"))
    w.fields.setPlainText("ad")
    w.port.setMinimum(0)
    w.port.setValue(0)
    w.start()
    assert not win.errors and w.site and not w.code.pixmap().isNull() and win.layers[0].name == "Saha kayıtları"
    assert ask(w.site.url, record(w.site, values={"ad": "x"}))[0] == 200
    wait(win, lambda: w.count == 1)
    url, layer = w.site.url, win.layers[0]
    assert layer.gdf["ad"].tolist() == ["x"]
    w.stop()
    with pytest.raises(OSError):
        ask(url)
    w.restore()                                             # haritada olan ikinci kez eklenmez
    assert len(layer.gdf) == 1
    win.layers.remove(layer)
    w.restore()
    assert win.layers[0].gdf["ad"].tolist() == ["x"] and not win.errors
    w.close()
