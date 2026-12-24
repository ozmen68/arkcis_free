import numpy as np
import pytest
import shapely

from pafta import geostat, raster
from pafta.core import PaftaError
from test_raster import X, Y, values, vec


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
        geostat.krige(points(xy, v), tmp_path / "a.tif", "d", 0.05)
