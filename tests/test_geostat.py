import numpy as np
import pytest
import shapely

from pafta import geostat, raster
from pafta.core import PaftaError
from test_raster import X, Y, dem, grid, values, vec


def field(n=400, seed=1, size=1000, reach=400, nugget=0.0):
    """Bilinen küresel variogramla üretilmiş değerler."""
    r = np.random.default_rng(seed)
    xy = r.uniform(0, size, (n, 2)) + [X, Y]
    m = geostat.Variogram("Küresel", nugget, 4.0, reach)
    c = m.cov(np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)))
    return xy, 50 + np.linalg.cholesky(c + 1e-9 * np.eye(n)) @ r.normal(size=n)


def points(xy, v):
    return vec(*shapely.points(xy), d=v)


def test_two_and_three_point_systems_by_hand():
    m = geostat.Variogram("Üstel", 0.0, 1.0, 3.0)         # C(h) = exp(-h)
    xy, v = np.array([[0.0, 0], [2, 0]]), np.array([10.0, 20])
    z, se = geostat.estimate(np.array([[1.0, 0]]), xy, v, m, "ordinary", 2)
    assert z[0] == pytest.approx(15)
    lam = 0.5 * (1 + np.exp(-2)) - np.exp(-1)
    assert se[0]**2 == pytest.approx(1 - np.exp(-1) + lam)
    z, _ = geostat.estimate(np.array([[0.5, 0]]), xy, v, m, "ordinary", 2)
    w = 0.5 + (np.exp(-0.5) - np.exp(-1.5)) / (2 * (1 - np.exp(-2)))
    assert z[0] == pytest.approx(10 * w + 20 * (1 - w))
    # basit kriging uzakta ortalamaya döner
    z, se = geostat.estimate(np.array([[500.0, 0]]), xy, v, m, "simple", 2)
    assert (z[0], se[0]) == pytest.approx((15, 1))


def test_exact_at_the_measurements_and_nugget_smooths_nearby():
    xy, v = field(60)
    m = geostat.fit(xy, v)
    z, se = geostat.estimate(xy, xy, v, m)
    assert np.allclose(z, v, atol=1e-6) and np.allclose(se, 0, atol=1e-3)


def test_variogram_is_recovered():
    got = [geostat.fit(*field(600, s, nugget=0.5), "Küresel") for s in range(4)]
    assert np.mean([m.reach for m in got]) == pytest.approx(400, rel=.3)
    assert np.mean([m.nugget + m.sill for m in got]) == pytest.approx(4.5, rel=.3)


def test_universal_kriging_reproduces_a_plane():
    r = np.random.default_rng(3)
    xy = r.uniform(0, 1000, (80, 2)) + [X, Y]
    plane = lambda p: 5 + 0.02 * (p[:, 0] - X) - 0.03 * (p[:, 1] - Y)
    m = geostat.Variogram("Küresel", 0.1, 1.0, 300)
    at = np.array([[X + 1200.0, Y + 500], [X + 300, Y + 300]])         # ilki verinin dışında
    assert np.allclose(geostat.estimate(at, xy, plane(xy), m, "universal", 16)[0], plane(at), atol=1e-4)


def test_errors_are_honest_and_beat_idw(tmp_path):
    xy, v = field(700, 5, nugget=0.2)
    a, b = slice(0, 500), slice(500, None)
    m = geostat.fit(xy[a], v[a])
    z, se = geostat.estimate(xy[b], xy[a], v[a], m)
    inside = np.abs(z - v[b]) < 1.96 * se
    assert .88 < inside.mean() <= 1
    d = np.hypot(*(xy[b][:, None] - xy[a][None]).transpose(2, 0, 1))
    near = np.argsort(d, 1)[:, :12]
    w = 1 / np.take_along_axis(d, near, 1)**2
    idw = (w * v[a][near]).sum(1) / w.sum(1)
    assert np.sqrt(np.mean((z - v[b])**2)) < np.sqrt(np.mean((idw - v[b])**2))


def test_raster_table_and_probability(tmp_path):
    xy, v = field(200, 2)
    layer = points(xy, v)
    out = {}
    for what in ("value", "error", "chance"):
        table, note, model = geostat.krige(layer, tmp_path / f"{what}.tif", "d", 50, "Küresel", what=what, limit=50.0)
        out[what] = values(type("L", (), {"raster": str(tmp_path / f"{what}.tif")}))
    assert out["value"].shape == out["error"].shape and np.isfinite(out["value"]).all()
    assert ((out["value"] > 50) == (out["chance"] > .5)).all() and out["error"].min() >= 0
    assert len(table) == 200 and note["R2"] > .5 and .6 < note["ölçekli_KOKH"] < 1.5
    # raster hücresi tek tek tahminle aynı
    with raster._open(type("L", (), {"raster": str(tmp_path / "value.tif"), "online": False, "name": "r"})) as s:
        at = np.array([s.xy(3, 7)])
    assert out["value"][3, 7] == pytest.approx(geostat.estimate(at, xy, v, model)[0][0], abs=1e-3)


def test_direction():
    r = np.random.default_rng(8)
    xy = r.uniform(0, 100, (50, 2))
    m = geostat.Variogram("Küresel", 0, 1, 50, 90, 0.25)       # doğu-batı uzun menzil
    turn = geostat._turn(m.angle, m.ratio)
    assert np.hypot(*(np.array([10.0, 0]) @ turn)) == pytest.approx(10) and np.hypot(*(np.array([0, 10.0]) @ turn)) == pytest.approx(40)
    assert np.isfinite(geostat.estimate(xy + 1, xy, xy[:, 0], m)[0]).all()


def test_clear_errors(tmp_path):
    xy, v = field(12)
    with pytest.raises(PaftaError, match="en az 10"):
        geostat.krige(points(xy[:5], v[:5]), tmp_path / "a.tif", "d", 10)
    with pytest.raises(PaftaError, match="aynı"):
        geostat.krige(points(xy, v * 0), tmp_path / "a.tif", "d", 10)
    with pytest.raises(PaftaError, match="milyon"):
        geostat.krige(points(xy, v), tmp_path / "a.tif", "d", 0.01)


def test_helper_raster_matches_reference_and_helps(tmp_path):
    """Yükseklikle ilişkili ölçüm: tahmin PyKrige'nin dış eğilimli sonucuyla aynı, hata yardımsızdan küçük."""
    r = np.random.default_rng(3)
    xy = r.uniform(0, 1000, (50, 2))
    e = np.sin(xy[:, 0] / 200) * 300 + 500 + r.normal(0, 30, 50)
    v = 20 - .0065 * e + r.normal(0, .3, 50)
    at = r.uniform(0, 1000, (5, 2))
    z, se = geostat.estimate(at, xy, v, geostat.Variogram("Küresel", .02, .1, 400), "drift", 50, e, np.sin(at[:, 0] / 200) * 300 + 500)
    assert np.allclose(z, [15.54600416, 15.91515256, 16.62130318, 14.82461802, 17.75056555], atol=1e-6)
    assert np.allclose(se, [0.2793706, 0.22724, 0.23515534, 0.26665713, 0.20236143], atol=1e-6)
    x, y = grid(100, 100)
    high = 800 + 600 * np.sin((x - X) / 90) * np.cos((y - Y) / 70)
    xy, noise = field(120, 4)
    seen = high[(100 - (xy[:, 1] - Y) / 10).astype(int).clip(0, 99), ((xy[:, 0] - X) / 10).astype(int).clip(0, 99)]
    layer = points(xy, 25 - .0065 * seen + (noise - 50) * .1)
    helper = dem(tmp_path, high)
    _, note, _ = geostat.krige(layer, tmp_path / "k.tif", "d", 20, kind="drift", helper=helper)
    assert note["KOKH"] < .5 * note["yardımsız_KOKH"] and note["ilişki"] < -.9
    hole = np.where((x > X + 400) & (x < X + 600), np.nan, high)
    geostat.krige(layer, tmp_path / "h.tif", "d", 20, kind="drift", helper=dem(tmp_path, hole, "h2"))
    got = values(type("L", (), {"raster": str(tmp_path / "h.tif")}))
    assert np.isnan(got[:, 23:27]).all() and np.isfinite(got[:, 2:17]).all()         # yardımcı veri yoksa tahmin de yok


def related(n, share, seed):
    """İlişkisi bilinen iki değişken."""
    r = np.random.default_rng(seed)
    xy = r.uniform(0, 1000, (n, 2))
    h = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    f = np.linalg.cholesky(1 - geostat.SHAPES["Küresel"](h / 350) + 1e-8 * np.eye(n)) @ r.normal(size=(n, 2))
    return xy + [X, Y], 10 + 3 * f[:, 0], 100 + 20 * (share * f[:, 0] + np.sqrt(1 - share**2) * f[:, 1])


def test_cokriging_finds_the_relation_and_uses_it(tmp_path):
    ratios, shares = [], []
    for seed in range(4):
        xy, a, b = related(500, .9, seed)
        _, note, _ = geostat.krige(points(xy[:60], a[:60]), tmp_path / f"{seed}.tif", "d", 100, kind="co", points=points(xy[60:], b[60:]), field2="d")
        ratios.append(note["KOKH"] / note["yardımsız_KOKH"])
        shares.append(note["ilişki"])
    assert np.mean(ratios) < .85 and .6 < np.mean(shares) <= 1
    xy, a, _ = related(300, .9, 9)
    other = related(500, .9, 10)
    _, note, _ = geostat.krige(points(xy, a), tmp_path / "n.tif", "d", 100, kind="co", points=points(other[0], other[2]), field2="d")
    assert note["KOKH"] < 1.02 * note["yardımsız_KOKH"]     # ilgisiz veri zarar vermez


def test_bayes_leave_one_out_and_uneven_ground():
    xy, v = field(40)
    b = geostat.Bayes(xy, v, geostat.fit(xy, v))
    z, se = b.estimate(xy, np.arange(40))
    _, _, w, models, _ = b.sets[0]
    keep = np.arange(40) != 7
    brute = [geostat.estimate(xy[[7]], xy[keep], v[keep], geostat.Variogram(b.model.shape, *m), "ordinary", 39)[0][0] for m in models]
    assert z[7] == pytest.approx(w @ np.array(brute), abs=1e-4) and len(w) > 3
    # yarısı düz, yarısı engebeli alanda tek variogram engebeli yarıda hatayı küçük gösterir
    r, cover = np.random.default_rng(1), []
    for _ in range(3):
        xy = r.uniform(0, 1000, (700, 2))
        h = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        f = [np.linalg.cholesky(1 - geostat.SHAPES["Küresel"](h / a) + 1e-8 * np.eye(700)) @ r.normal(size=700) for a in (800, 250)]
        t = 1 / (1 + np.exp(-(xy[:, 0] - 500) / 40))
        v = (1 - t) * .5 * f[0] + t * 4 * f[1]
        a, c = slice(0, 400), np.arange(700) >= 400
        c &= xy[:, 0] > 550
        m = geostat.fit(xy[a], v[a])
        cover.append([np.mean(np.abs(z - v[c]) < 1.645 * s) for z, s in (geostat.estimate(xy[c], xy[a], v[a], m), geostat.Bayes(xy[a], v[a], m).estimate(xy[c]))])
    plain, bayes = np.mean(cover, 0)
    assert bayes > .86 and bayes > plain + .05


def test_bayes_raster_has_no_steps(tmp_path):
    xy, v = field(300, 6)
    for what in ("value", "chance"):
        geostat.krige(points(xy, v), tmp_path / f"{what}.tif", "d", 10, kind="bayes", what=what, limit=50.0)
    z = values(type("L", (), {"raster": str(tmp_path / "value.tif")}))
    p = values(type("L", (), {"raster": str(tmp_path / "chance.tif")}))
    assert np.isfinite(z).all() and 0 <= p.min() and p.max() <= 1 and np.abs(np.diff(z, axis=0)).max() < 3
    assert p[z > 52].min() > .5 > p[z < 48].max()


def test_new_kinds_have_clear_errors(tmp_path):
    xy, v = field(30)
    for kind, match in (("drift", "Yardımcı raster"), ("co", "Yardımcı ölçümler")):
        with pytest.raises(PaftaError, match=match):
            geostat.krige(points(xy, v), tmp_path / "a.tif", "d", 50, kind=kind)
    far = dem(tmp_path, np.random.default_rng(0).normal(size=(9, 9)), x=X + 90000)
    with pytest.raises(PaftaError, match="kapsamalı"):
        geostat.krige(points(xy, v), tmp_path / "a.tif", "d", 50, kind="drift", helper=far)
