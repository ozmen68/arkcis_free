import itertools

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Point, box

from pafta import network as nw
from pafta.core import PaftaError

X, Y = 500000.0, 4400000.0      # dilim ortası: ölçek 1'e çok yakın (TM30 k=1)


def roads(*lines, crs=5254, **cols):
    return gpd.GeoDataFrame({k: v for k, v in cols.items()} or {"id": range(len(lines))},
                            geometry=[LineString([(X + a, Y + b) for a, b in l]) for l in lines], crs=crs)


def pts(*xy, crs=5254, **cols):
    return gpd.GeoDataFrame({k: v for k, v in cols.items()} or {"id": range(len(xy))},
                            geometry=[Point(X + a, Y + b) for a, b in xy], crs=crs)


def grid(n=6, step=100, **kw):
    lines = [[(i * step, j * step) for i in range(n)] for j in range(n)] + [[(i * step, j * step) for j in range(n)] for i in range(n)]
    return roads(*lines, **kw)


def total(legs):
    return legs["toplam_m"].iloc[-1]


def test_route_on_grid_has_manhattan_length():
    net = nw.Network(grid(), "length")
    assert net.n == 36 - 4 + 4 and len(net.u) == 60
    legs, halts, guide = nw.route(net, pts((0, 0), (500, 300), (100, 0)), ["a", "b", "c"])
    assert legs["mesafe_m"].tolist() == pytest.approx([800, 700], rel=2e-4)
    assert legs.crs == net.crs and halts["durak"].tolist() == ["a", "b", "c"]
    assert guide["mesafe_m"].sum() == pytest.approx(total(legs))
    assert guide["tarif"].iloc[-1] == "Varış: c"


def test_stops_in_the_middle_of_edges_and_on_the_same_edge():
    net = nw.Network(grid(), "length")
    legs, *_ = nw.route(net, pts((30, 4), (70, -3), (70, 100)), list("abc"))
    assert legs["mesafe_m"].tolist() == pytest.approx([40, 160], rel=1e-3)     # 30->70; 70->100->(100,100)->70
    assert shapely.get_coordinates(legs.geometry.iloc[0]) == pytest.approx(np.array([[X + 30, Y], [X + 70, Y]]))
    same, *_ = nw.route(net, pts((30, 0), (30, 5)), list("ab"))
    assert same["mesafe_m"][0] == 0


def test_oneway_and_speed():
    r = roads([(0, 0), (100, 0)], [(0, 0), (0, 100), (100, 100), (100, 0)], yön=["F", ""], hız=[None, "60 km/h"])
    net = nw.Network(r, "time", "hız", 30, "yön")
    legs, *_ = nw.route(net, pts((0, 0), (100, 0), (0, 0)), list("aba"))
    assert legs["süre_dk"].tolist() == pytest.approx([0.2, 0.3], rel=1e-3)
    assert legs["mesafe_m"].tolist() == pytest.approx([100, 300], rel=1e-3)
    back = nw.Network(r.assign(yön=["T", ""]), "length", None, 30, "yön")
    assert nw.route(back, pts((0, 0), (100, 0)), list("ab"))[0]["mesafe_m"][0] == pytest.approx(300, rel=1e-3)
    # Tek yönlü yolun ortasında başlayan rota geri gidemez
    mid = nw.route(net, pts((50, 0), (0, 0)), list("ab"))[0]
    assert mid["mesafe_m"][0] == pytest.approx(350, rel=1e-3)
    dead = nw.Network(r.iloc[:1], "length", oneway="yön")
    with pytest.raises(PaftaError, match="arasında yol yok"):
        nw.route(dead, pts((100, 0), (0, 0)), list("ab"))


def test_connectivity_choices():
    r = roads([(0, 0), (100, 0), (200, 0)], [(100, 0), (100, 100)], [(150, -50), (150, 50)])
    assert nw.Network(r, "length", join="vertex").components()[1] == pytest.approx([300, 100], rel=1e-3)
    assert len(nw.Network(r, "length", join="end").components()[1]) == 3
    net = nw.Network(r, "length", join="cross")
    assert len(net.components()[1]) == 1
    assert nw.route(net, pts((150, 50), (100, 100)), list("ab"))[0]["mesafe_m"][0] == pytest.approx(200, rel=1e-3)
    # yuvarlama farkı kadar ayrık uçlar birleşir
    tiny = roads([(0, 0), (100, 0)], [(100.0004, 0), (200, 0)])
    assert len(nw.Network(tiny, "length").components()[1]) == 1


def test_parallel_roads_take_the_cheapest_and_multilines_work():
    r = roads([(0, 0), (100, 0)], [(0, 0), (50, 200), (100, 0)])
    net = nw.Network(r.iloc[::-1], "length")
    assert nw.route(net, pts((0, 0), (100, 0)), list("ab"))[0]["mesafe_m"][0] == pytest.approx(100, rel=1e-3)
    m = gpd.GeoDataFrame({"id": [1]}, geometry=[MultiLineString([[(X, Y), (X + 9, Y)], [(X + 9, Y), (X + 20, Y)]])], crs=5254)
    assert len(nw.Network(m, "length").u) == 2


def test_barriers():
    r = grid(3)
    stops = pts((0, 0), (200, 0))
    for wall in (pts((150, 3)), roads([(150, -20), (150, 20)]), gpd.GeoDataFrame(geometry=[box(X + 120, Y - 5, X + 160, Y + 5)], crs=5254)):
        net = nw.Network(r, "length", barriers=wall)
        assert total(nw.route(net, stops, list("ab"))[0]) == pytest.approx(400, rel=1e-3)
        near = nw.route(net, pts((100, 0), (110, 0)), list("ab"))[0]
        assert total(near) == pytest.approx(10, rel=1e-2)      # engelin önündeki parça açık kalır
    with pytest.raises(PaftaError, match="yol yok"):
        net = nw.Network(r, "length", barriers=gpd.GeoDataFrame(geometry=[box(X + 40, Y - 50, X + 60, Y + 500)], crs=5254))
        nw.route(net, stops, list("ab"))


def test_geographic_and_mercator_roads_use_true_metres():
    base = grid()
    want = total(nw.route(nw.Network(base, "length"), pts((0, 0), (500, 300)), list("ab"))[0])
    for crs in (4326, 3857):
        net = nw.Network(base.to_crs(crs), "length")
        legs = nw.route(net, pts((0, 0), (500, 300)), list("ab"))[0]
        assert total(legs) == pytest.approx(want, rel=1e-3) and legs.crs == base.to_crs(crs).crs


def test_order_is_optimal_against_brute_force():
    rng = np.random.default_rng(1)
    for end in ("free", "last", "return"):
        c = rng.uniform(1, 100, (7, 7))
        np.fill_diagonal(c, 0)

        def cost(t):
            return sum(c[a, b] for a, b in zip(t[:-1], t[1:]))
        tours = [(0, *p) for p in itertools.permutations(range(1, 7))]
        tours = [t + (0,) for t in tours] if end == "return" else [t for t in tours if t[-1] == 6] if end == "last" else tours
        assert cost(nw.best_order(c, end)) == pytest.approx(min(map(cost, tours)))
    # sezgisel yöntem: çember üzerindeki 40 noktanın en iyi turu çemberin kendisidir
    a = rng.permutation(40) / 40 * 2 * np.pi
    xy = np.c_[np.cos(a), np.sin(a)]
    c = np.hypot(*(xy[:, None] - xy[None]).T)
    t = nw.best_order(c, "return")
    assert sorted(t[:-1]) == list(range(40)) and nw._length(t, c) == pytest.approx(80 * np.sin(np.pi / 40))
    # yönlü maliyetlerde iyileştirme hesabı gerçek uzunlukla aynı kalır
    c = rng.uniform(1, 100, (30, 30))
    np.fill_diagonal(c, 0)
    start = list(range(30))
    better = nw._improve(start, c)
    assert better[0] == 0 and better[-1] == 29 and sorted(better) == start and nw._length(better, c) < nw._length(start, c) / 3


def test_route_modes_and_unreachable_names():
    net = nw.Network(grid(), "length")
    s = pts((0, 0), (500, 0), (100, 0), (300, 0))
    names = list("abcd")
    assert nw.route(net, s, names, "free")[1]["durak"].tolist() == list("acdb")
    assert nw.route(net, s, names, "last")[1]["durak"].tolist() == list("acbd")
    back = nw.route(net, s, names, "return")
    assert back[1]["durak"].iloc[-1] == "a" and total(back[0]) == pytest.approx(1000, rel=1e-3)
    assert nw.route(net, s, names, "given_return")[1]["durak"].tolist() == list("abcda")
    with pytest.raises(PaftaError, match="uzak.*b|b"):
        nw.route(net, pts((0, 0), (5000, 0)), list("ab"), snap=100)


def test_directions_turns():
    r = roads([(0, 0), (100, 0)], [(100, 0), (100, 100)], [(100, 100), (200, 100)], ad=["Ova Cd.", "Dere Sk.", "Ova Cd."])
    net = nw.Network(r, "length", name="ad")
    text = nw.route(net, pts((0, 0), (200, 100)), list("ab"))[2]["tarif"].tolist()
    assert text == ["Yola çık: Ova Cd.", "Sola dön: Dere Sk.", "Sağa dön: Ova Cd.", "Varış: b"]


def test_service_area():
    net = nw.Network(roads([(0, 0), (1000, 0)]), "length")
    area, lines = nw.service_area(net, pts((400, 0)), ["t"], [100, 300], width=10)
    assert lines["yol_m"].tolist() == pytest.approx([200, 600], rel=1e-3)
    assert area["aralık"].tolist() == ["0 - 100 m", "100 - 300 m"]
    assert area.geometry[1].intersection(area.geometry[0]).area < 1e-3
    full, _ = nw.service_area(net, pts((400, 0)), ["t"], [100, 300], width=10, rings=False)
    assert full.geometry[1].covers(full.geometry[0])
    oneway = nw.Network(roads([(0, 0), (1000, 0)], yön=["F"]), "length", oneway="yön")
    ahead = nw.service_area(oneway, pts((400, 0)), ["t"], [100])[1].geometry[0]
    behind = nw.service_area(oneway, pts((400, 0)), ["t"], [100], reverse=True)[1].geometry[0]
    assert ahead.bounds[0] == pytest.approx(X + 400) and behind.bounds[2] == pytest.approx(X + 400)
    # iki ucundan sınıra yaklaşılan parça ortada boş kalır
    loop = nw.Network(roads([(0, 0), (0, 100), (100, 100), (100, 0)], [(0, 0), (100, 0)]), "length")
    assert nw.service_area(loop, pts((50, 0)), ["t"], [100])[1]["yol_m"][0] == pytest.approx(200, rel=1e-3)
    one, _ = nw.service_area(net, pts((100, 0), (900, 0)), ["a", "b"], [100], merge=True)
    assert len(one) == 1


def test_closest_and_matrix():
    r = roads([(0, 0), (100, 0)], [(100, 0), (100, 100), (0, 100), (0, 0)], yön=["F", ""])
    net = nw.Network(r, "length", oneway="yön")
    fire, home = pts((0, 0)), pts((100, 0))
    assert nw.closest(net, home, ["ev"], fire, ["itfaiye"], from_place=True)[0]["mesafe_m"][0] == pytest.approx(100, rel=1e-3)
    out, lost = nw.closest(net, home, ["ev"], fire, ["itfaiye"], from_place=False)
    assert out["mesafe_m"][0] == pytest.approx(300, rel=1e-3) and lost == []
    # rota tesisten çıkıyorsa çizgi de tesisten başlar
    line = nw.closest(net, home, ["ev"], fire, ["itfaiye"], from_place=True)[0].geometry[0]
    assert line.coords[0] == pytest.approx((X, Y)) and line.coords[-1] == pytest.approx((X + 100, Y))
    m = nw.matrix(net, pts((0, 0), (100, 0)), ["a", "b"])
    assert dict(zip(zip(m["kaynak"], m["hedef"]), m["mesafe_m"].round())) == {("a", "b"): 100, ("b", "a"): 300}
    assert len(nw.matrix(net, pts((0, 0), (100, 0)), ["a", "b"], limit=200)) == 1


def test_inspect_finds_gaps():
    out = nw.inspect(nw.Network(roads([(0, 0), (100, 0)], [(101, 0), (200, 0)], [(0, 900), (50, 900)]), "length"))
    assert out[0]["ana_ağ"].tolist().count("evet") == 1
    assert out[1]["durum"].str.contains("bağlı değil").sum() == 2


def brute(cost, w, k):
    return min((w * cost[:, list(s)].min(1)).sum() for s in itertools.combinations(range(cost.shape[1]), k))


def test_sites_match_brute_force():
    rng = np.random.default_rng(3)
    for seed in range(6):
        p, q = rng.uniform(0, 100, (40, 2)), rng.uniform(0, 100, (12, 2))
        c = np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1))
        w = rng.integers(1, 9, 40).astype(float)
        s, who = nw.choose_sites(c, w, "median", 3)
        assert (w * c[np.arange(40), who]).sum() == pytest.approx(brute(c, w, 3))
        assert len(s) == 3
        s, who = nw.choose_sites(c, w, "cover", 3, 20)
        assert w[who < 0].sum() == pytest.approx(brute(np.where(c <= 20, 0., 1.), w, 3))
        s, _ = nw.choose_sites(c, w, "minimum", 0, 40)
        able = (c <= 40).any(1)
        assert (c[able][:, s] <= 40).any(1).all()
        assert not any((c[able][:, list(t)] <= 40).any(1).all() for t in itertools.combinations(range(12), len(s) - 1))
        s, _ = nw.choose_sites(c, w, "attend", 3, 30)
        assert (w * np.minimum(c[:, s] / 30, 1).min(1)).sum() == pytest.approx(brute(np.minimum(c / 30, 1), w, 3))
    must = np.zeros(12, bool)
    must[5] = True
    for goal in ("median", "cover", "attend", "minimum"):
        assert 5 in nw.choose_sites(c, w, goal, 3, 40, must)[0]


def test_allocate_layers():
    net = nw.Network(grid(), "length")
    out = nw.allocate(net, pts((0, 0), (100, 0), (500, 500), n=[1, 1, 5]), list("abc"), "n", pts((0, 100), (500, 400)), ["K", "G"],
                      "median", 1)
    assert out[0]["tesis"].tolist() == ["G"] and out[0]["talep"][0] == 7 and len(out[1]) == 3
    near = nw.allocate(net, pts((0, 0), (500, 500)), list("ab"), None, pts((0, 100)), ["K"], "cover", 1, 150)
    assert near[2]["talep_noktası"].tolist() == ["b"] and near[0]["talep_yüzde"][0] == 50


def test_vehicles_respect_limits():
    net = nw.Network(grid(), "length")
    rng = np.random.default_rng(2)
    orders = pts(*(rng.integers(0, 6, (15, 2)) * 100 + 0.0), yük=[2] * 15)
    names = [str(i) for i in range(15)]
    cars, stops = nw.vehicles(net, pts((0, 0)), orders, names, "yük", 10)
    assert len(cars) == 3 and (cars["yük"] <= 10).all() and sorted(stops["sipariş"], key=int) == names
    assert cars["mesafe_m"].sum() < 9000
    cars, _ = nw.vehicles(net, pts((0, 0)), orders, names, None, 0, longest=2200)
    assert (cars["mesafe_m"] <= 2201).all()
    with pytest.raises(PaftaError, match="araç gerekiyor"):
        nw.vehicles(net, pts((0, 0)), orders, names, "yük", 10, count=2)
    with pytest.raises(PaftaError, match="aşan siparişler"):
        nw.vehicles(net, pts((0, 0)), orders, names, "yük", 1)
    timed = nw.Network(grid(), "time", default=60)
    cars, stops = nw.vehicles(timed, pts((0, 0)), orders.iloc[:3], names[:3], service=5)
    assert cars["süre_dk"][0] == pytest.approx(cars["mesafe_m"][0] / 1000 + 15, rel=1e-3)


def test_breaks_text():
    assert nw.breaks_of("15; 5;10") == [5, 10, 15] and nw.breaks_of("2,5; 5") == [2.5, 5]
    for bad in ("", "a", "0; 5"):
        with pytest.raises(PaftaError):
            nw.breaks_of(bad)


def test_random_network_matches_simple_dijkstra():
    """Rastgele tek yönlü ağda sonuçları bağımsız, basit bir yöntemle karşılaştırır."""
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 1000, (40, 2))
    pairs = [(i, j) for i in range(40) for j in np.argsort(np.hypot(*(xy - xy[i]).T))[1:4]]
    way = rng.choice(["F", "T", ""], len(pairs))
    net = nw.Network(roads(*[[xy[i], xy[j]] for i, j in pairs], yön=way), "length", oneway="yön")
    d = np.full((40, 40), np.inf)
    np.fill_diagonal(d, 0)
    for (i, j), w in zip(pairs, way):
        l = np.hypot(*(xy[i] - xy[j]))
        if w != "T":
            d[i, j] = min(d[i, j], l)
        if w != "F":
            d[j, i] = min(d[j, i], l)
    for k in range(40):
        d = np.minimum(d, d[:, [k]] + d[[k]])
    g, (a,) = net.graph(nw.points_of(pts(*xy), net.work))
    assert g.table(a, a) == pytest.approx(d, rel=1e-3)
    assert g.table(a, a, reverse=True) == pytest.approx(d.T, rel=1e-3)
    for i, j in ((0, 9), (3, 30), (12, 25)):
        if np.isfinite(d[i, j]):
            p = g.paths(a[i], [a[j]])[0]
            line = g.line(p)
            assert line.length == pytest.approx(d[i, j], rel=1e-3)
            assert line.coords[0] == pytest.approx((X + xy[i][0], Y + xy[i][1]))


def test_service_area_shortcut_gives_the_same_area():
    """Halka halka hesap, her sınırı tek başına hesaplamakla aynı alanı verir."""
    net = nw.Network(grid(12), "length")
    for holes in (True, False):
        many, _ = nw.service_area(net, pts((320, 510)), ["t"], [150, 400, 700], width=20, rings=False, holes=holes)
        for top, got in zip((150, 400, 700), many.geometry):
            alone = nw.service_area(net, pts((320, 510)), ["t"], [top], width=20, rings=False, holes=holes)[0].geometry[0]
            assert got.symmetric_difference(alone).area < 1
