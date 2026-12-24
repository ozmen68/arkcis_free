import json
import urllib.error
import urllib.request

import numpy as np
import pytest
import shapely

from pafta import core, online, server, webmap
from pafta.core import PaftaError
from test_raster import X, Y, vec
from test_stats import app, city  # noqa: F401


def body(page):
    return json.loads(page.split('id="data">')[1].split("</script>")[0])


def test_web_map_carries_the_data_safely():
    c = city(50)
    c.gdf["not"] = "</script><img src=x onerror=alert(1)>"
    c.cat_field, c.cats = "tür", [["A", "#ff0000"], ["B", "#0000ff"]]
    p = vec(shapely.box(X, Y, X + 100, Y + 100).difference(shapely.box(X + 20, Y + 20, X + 40, Y + 40)), None, ad=["x", "y"])
    p.label_field = "ad"
    page = webmap.build("A <b>", [c, p], core.parse_crs("5254"), [X, Y, X + 2000, Y + 2000], hide={(c.name, "a")})
    d = body(page)
    assert page.count("</script>") == 2 and "<img" not in page and "<title>A &lt;b&gt;</title>" in page
    a, b = d["layers"]
    assert len(a["feats"]) == 50 and "a" not in a["fields"] and len(a["feats"][0]["p"]) == len(a["fields"])
    assert {a["colors"][f["k"]] for f in a["feats"]} == {"#ff0000", "#0000ff"}
    assert len(b["feats"]) == 1 and len(b["feats"][0]["c"]) == 2 and b["feats"][0]["l"] == "x"
    want = shapely.get_coordinates(c.gdf.to_crs(3857).geometry.iloc[0])[0]
    assert np.allclose(np.array(a["feats"][0]["c"][0]) + d["origin"], want, atol=.01)
    with pytest.raises(PaftaError, match="tanımsız"):
        webmap.build("x", [vec(shapely.Point(1, 1), crs=None)], None, [0, 0, 1, 1])


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.headers["Content-Type"], r.read()


@pytest.fixture
def site():
    c, z = city(300), vec(shapely.box(X, Y, X + 1000, Y + 1000), ad=["Bölge"])
    c.name, z.name, z.color = "Olay Yeri", "Olay yeri", "#ff0000"
    z.fill, z.width = 1.0, 0
    s = server.Publisher("Yayın", [c, z], core.parse_crs("5254"), [X, Y, X + 2000, Y + 2000], port=0)
    yield s, c, z
    s.stop()


def test_wms_is_readable_by_our_own_client_and_draws(site):
    from PySide6.QtGui import QImage
    s, c, z = site
    assert list(s.layers) == ["olay_yeri", "olay_yeri_2"] and s.url.startswith("http://localhost:")
    assert "Yayın" in get(s.url)[1].decode()
    found = online.wms_layers(s.url + "wms")
    assert found
    b = z.gdf.to_crs(4326).total_bounds
    mid = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
    small = [mid[0] - 1e-4, mid[1] - 1e-4, mid[0] + 1e-4, mid[1] + 1e-4]
    flip = [small[1], small[0], small[3], small[2]]
    for version, name, box in (("1.3.0", "crs", flip), ("1.1.1", "srs", small)):
        kind, data = get(f"{s.url}wms?service=WMS&request=GetMap&version={version}&layers=olay_yeri_2&styles=&{name}=EPSG:4326&bbox={','.join(map(str, box))}&width=40&height=30&format=image/png&transparent=true")
        img = QImage.fromData(data)
        assert kind == "image/png" and (img.width(), img.height()) == (40, 30) and img.pixelColor(20, 15).name() == "#ff0000"
    for bad, text in (("layers=yok&crs=EPSG:3857&bbox=0,0,1,1&width=9&height=9", "LayerNotDefined"), ("layers=olay_yeri&crs=EPSG:9999", "InvalidCRS"),
                      ("layers=olay_yeri&crs=EPSG:3857&bbox=0,0,1,1&width=99999&height=9", "InvalidParameterValue")):
        assert text in get(f"{s.url}wms?request=GetMap&{bad}")[1].decode()


def test_features_api(site):
    s, c, _ = site
    at = s.url + "ogc/collections/olay_yeri/items"
    assert len(json.loads(get(s.url + "ogc/collections")[1])["collections"]) == 2
    kind, data = get(at + "?limit=120")
    d, seen = json.loads(data), []
    assert kind == "application/geo+json" and d["numberMatched"] == 300
    while True:
        seen += [f["id"] for f in d["features"]]
        more = [l["href"] for l in d["links"] if l["rel"] == "next"]
        if not more:
            break
        d = json.loads(get(more[0])[1])
    assert seen == list(range(1, 301))
    g = c.gdf.to_crs(4326)
    b = g.total_bounds
    half = [b[0], b[1], (b[0] + b[2]) / 2, b[3]]
    d = json.loads(get(f"{at}?limit=1000&bbox={','.join(map(str, half))}")[1])
    assert d["numberMatched"] == int((g.geometry.x <= half[2]).sum())
    one = json.loads(get(at + "/7")[1])
    assert np.allclose(one["geometry"]["coordinates"], [g.geometry.x[6], g.geometry.y[6]]) and one["properties"]["tür"] == c.gdf["tür"][6]
    for bad in ("/9999", "?limit=x", "?bbox=1,2"):
        with pytest.raises(urllib.error.HTTPError):
            get(at + bad)


def test_local_site_refuses_other_names(site):
    s, *_ = site
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(urllib.request.Request(s.url.replace("localhost", "127.0.0.1"), headers={"Host": "kotu.example"}))
    assert exc.value.code == 403
    with pytest.raises(PaftaError, match="kapı"):
        server.Publisher("x", list(s.layers.values()), s.crs, [X, Y, X + 1, Y + 1], port=s.port)
