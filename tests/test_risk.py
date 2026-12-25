import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from test_flood import layer, surface

from pafta import core, demedit, risk


def read(l):
    with rasterio.open(l.raster) as src:
        return src.read(1, masked=True)


def test_soil_loss_multiplies_the_factors(tmp_path):
    ls = surface(tmp_path / "ls.tif", np.full((20, 20), 2.0))
    ndvi = surface(tmp_path / "n.tif", np.full((20, 20), 0.5))
    a = read(risk.soil_loss(ls, str(tmp_path / "a.tif"), 1000, .03, .2, .5))
    assert a.mean() == pytest.approx(1000 * .03 * 2 * .2 * .5)
    b = read(risk.soil_loss(ls, str(tmp_path / "b.tif"), 1000, .03, ndvi=ndvi))
    assert b.mean() == pytest.approx(60 * np.exp(-2), rel=1e-5)
    k = risk.soil_loss(ls, str(tmp_path / "k.tif"), 1000, .03, .2, .5, classes=True)
    assert set(np.unique(read(k))) == {2} and k.raster_classes[1][1].startswith("Hafif")
    with pytest.raises(core.PaftaError, match="NDVI"):
        risk.soil_loss(ls, str(tmp_path / "c.tif"), 1, 1, ndvi=surface(tmp_path / "n2.tif", np.full((20, 20), 120.)))


@pytest.mark.parametrize("method", ["logit", "ratio"])
def test_landslides_follow_the_true_cause(tmp_path, method):
    rng = np.random.default_rng(3)
    r, c = np.mgrid[0:200, 0:200]
    slope = surface(tmp_path / "eğim.tif", c * .2 + rng.normal(0, 1, c.shape))
    noise = surface(tmp_path / "gürültü.tif", rng.normal(0, 1, c.shape))
    at = [(500000 + x * 10, 4500000 - y * 10) for x, y in zip(rng.uniform(150, 198, 40), rng.uniform(2, 198, 40))]
    slides = layer([shapely.Point(p).buffer(25) for p in at])
    out, table, rows = risk.landslide([slope, noise], slides, str(tmp_path / "h.tif"), method)
    got = dict(rows)
    assert .85 < got["Öğrenmede kullanılmayan heyelanlarda AUC"] <= 1
    v = read(out)
    assert v[:, 170:].mean() > v[:, :60].mean() + .3 and 0 <= v.min() and v.max() <= 1
    steep = table[table["etken"] == "eğim"]
    assert steep["frekans_oranı"].iloc[-1] > 2 and steep["frekans_oranı"].iloc[0] == 0
    assert steep["alan_%"].sum() == pytest.approx(100, abs=.1)
    # rastgele yerlere konan heyelanlarda yöntem başarı uydurmaz
    fake = layer([shapely.Point(500000 + x * 10, 4500000 - y * 10).buffer(25) for x, y in rng.uniform(2, 198, (60, 2))])
    rows = dict(risk.landslide([slope, noise], fake, str(tmp_path / "s.tif"), method)[2])
    assert abs(rows["Öğrenmede kullanılmayan heyelanlarda AUC"] - .5) < .17


def test_dem_editing_and_undo(tmp_path):
    r, c = np.mgrid[0:60, 0:60]
    z = 100 + c * .5
    bump = z.copy(); bump[20:30, 20:30] += 15                 # bina
    src = surface(tmp_path / "z.tif", bump)
    work = demedit.copy(src, str(tmp_path / "iş.tif"))
    s = demedit.Session(work.raster)
    house = shapely.box(500000 + 190, 4500000 - 310, 500000 + 310, 4500000 - 190)
    s.change(house, "fill")
    assert np.abs(read(work) - z).max() < 1e-3                # bina silinince eğimli arazi geri gelir
    s.change(house, "flat", 90)
    assert read(work)[25, 25] == 90
    s.change(house, "shift", 2, blend=30)
    v = read(work)
    assert v[25, 25] == 92 and 90 < v[19, 25] < 92
    assert s.undo() and s.undo() and np.abs(read(work) - z).max() < 1e-3
    assert s.redo() and read(work)[25, 25] == 90
    assert s.undo() and s.undo() and not s.undo()
    assert np.array_equal(read(work), read(src))              # özgün hâl
    s.change(house, "least", 112)
    assert read(work)[19:31, 19:31].min() == 112
    with pytest.raises(core.PaftaError):
        s.change(shapely.box(0, 0, 10, 10), "flat", 1)
