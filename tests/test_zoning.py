"""18. madde: ortaklık payı, sınırlar ve dağıtım."""
import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from pafta import core, zoning

CRS = core.parse_crs(5254)
X, Y = 500000, 4400000


def lay(geoms, **f):
    return core.Layer("k", gpd.GeoDataFrame(f, geometry=[shapely.affinity.translate(g, X, Y) for g in geoms], crs=CRS))


def village(rows=5, cols=8, w=50, h=40):
    """Aralarında eski yol bulunan parseller, dört imar adası."""
    parcels = [box(c * w, r * h + (10 if r > 2 else 0), (c + 1) * w, (r + 1) * h + (10 if r > 2 else 0)) for r in range(rows) for c in range(cols)]
    zone = box(0, 0, cols * w, rows * h + 10)
    blocks = [box(10, 10, 190, 95), box(210, 10, 390, 95), box(10, 115, 190, 200), box(210, 115, 390, 200)]
    return lay(parcels, no=[f"10/{i + 1}" for i in range(len(parcels))], malik=[f"M{i % 30}" for i in range(len(parcels))]), lay([zone]), lay(blocks)


def test_share_follows_the_book():
    p, z, b = village()
    t, rows, zone, ada = zoning.share(p, z, b, "no", owner="malik")
    v = {r[0]: r[1] for r in rows}
    total, private = 40 * 2000, 4 * 180 * 85
    assert v["Kapanan yol ve tescil dışı alan"] == pytest.approx(4000) and v["Kamu alanı (yol, park ve benzeri)"] == pytest.approx(84000 - private)
    assert v["Kesilecek düzenleme ortaklık payı"] == pytest.approx(84000 - private - 4000) == pytest.approx(total - private)
    assert v["Düzenleme ortaklık payı oranı (DOPO)"] == round((total - private) / total, 7)
    assert t["tahsis"].sum() == pytest.approx(private, abs=.5) and (t["giren_alan"] - t["DOP"] - t["tahsis"]).abs().max() < 1e-9


def test_limit_surplus_deed_and_earlier_cut():
    p, z, b = village()
    small = lay([box(10, 10, 190, 95), box(210, 10, 390, 95)])
    t, rows, zone, ada = zoning.share(p, z, small, "no")
    v = {r[0]: r[1] for r in rows}
    assert v["Düzenleme ortaklık payı oranı (DOPO)"] == .45 and v["%45 sınırını aşan, kamu eliyle karşılanacak alan"] == pytest.approx(80000 * .55 - 30600)
    new, book = zoning.distribute(t, zone, ada, rows)
    assert new.area.sum() == pytest.approx(30600, abs=.1) and t["kamulaştırma"].sum() == pytest.approx(13400, abs=1)
    wide = lay([box(0, 0, 400, 205)])
    t, rows, zone, ada = zoning.share(p, z, wide, "no")
    assert dict((r[0], r[1]) for r in rows)["İhtiyaçtan fazla kapanan yol; idare adına tescil edilir"] == pytest.approx(2000) and t["DOP"].sum() == 0
    new, book = zoning.distribute(t, zone, ada, rows)
    assert book.loc[book["eski_parsel"] == "İdare", "hisse_alanı"].sum() == pytest.approx(2000, abs=1)
    p.gdf["tapu"] = 2010.0
    p.gdf.loc[0, "tapu"] = 3000.0
    p.gdf["kesik"] = 0.0
    p.gdf.loc[[1, 2], "kesik"] = [10.0, 40.0]
    t, rows, *_ = zoning.share(p, z, b, "no", "tapu", 2, "kesik")
    d = {r[0]: r[1] for r in rows}["Düzenleme ortaklık payı oranı (DOPO)"]
    assert t["giren_alan"][:2].tolist() == [2000, 2010] and "uyuşmuyor" in t["açıklama"][0]
    assert t["DOP"][1] == pytest.approx(2010 * (d - .1) / .9, abs=.01) and t["DOP"][2] == 0 and t["DOP"].sum() == pytest.approx(t["giren_alan"].sum() - 61200, abs=1)
    over = lay([box(0, 0, 50, 50), box(40, 0, 90, 50)])
    with pytest.raises(core.PaftaError, match="üst üste"):
        zoning.share(over, z, b)


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_distribution_balances(layout):
    p, z, b = village()
    t, rows, zone, ada = zoning.share(p, z, b, "no", owner="malik")
    new, book = zoning.distribute(t, zone, ada, rows, 400, None, layout)
    assert new["alan"].sum() == pytest.approx(61200, abs=.1) and (new["alan"] >= 399.5).all() and (new.geom_type == "Polygon").all()
    for i, g in enumerate(new.geometry):
        assert new.geometry[i + 1:].intersection(g).area.max() < 1e-3 or i == len(new) - 1
    assert shapely.union_all(new.geometry.values).symmetric_difference(shapely.union_all(ada.geometry.values)).area < .01
    got = book.groupby("eski_parsel")["hisse_alanı"].sum()
    assert np.abs(got[t["parsel"]].to_numpy() - t["tahsis"].to_numpy()).max() < .1                      # herkes hakkı kadarını alır
    for (a, n), g in book.groupby(["yeni_ada", "yeni_parsel"]):
        if len(g) > 1:
            pay = [tuple(map(int, h.split("/"))) for h in g["hisse"]]
            assert sum(q[0] for q in pay) == pay[0][1] and np.allclose([q[0] / q[1] * g["yeni_parsel_alanı"].iat[0] for q in pay], g["hisse_alanı"], atol=.01)
    seat = dict(zip(t["parsel"], t.representative_point()))
    where = {(a, n): g for a, n, g in zip(new["ada"], new["parsel"], new.geometry)}
    far = [seat[r.eski_parsel].distance(where[r.yeni_ada, r.yeni_parsel]) for r in book.itertuples()]
    assert np.average(far, weights=book["hisse_alanı"]) < 45                                            # eski yerine yakın
    assert len(book) < 40 + 4 + 40


def test_owner_gets_one_lot_per_block():
    p, z, b = village()
    p.gdf["malik"] = [["Ayşe", "Can"][i % 2] for i in range(40)]
    t, rows, zone, ada = zoning.share(p, z, b, "no", owner="malik")
    new, book = zoning.distribute(t, zone, ada, rows, 400, by_owner=True)
    assert len(new) == 8 and new["alan"].sum() == pytest.approx(61200, abs=.1)
