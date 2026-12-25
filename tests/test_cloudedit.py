import laspy
import numpy as np
import pytest
import shapely

from pafta import cloud, cloudedit, core


@pytest.fixture
def path(tmp_path):
    rng = np.random.default_rng(1)
    n = 40_000
    x, y = rng.uniform(0, 200, n), rng.uniform(0, 100, n)
    house = (x > 80) & (x < 100) & (y > 40) & (y < 60)
    z = np.where(house, 110, 100)
    las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
    las.header.offsets, las.header.scales = [500000, 4400000, 0], [.001] * 3
    las.x, las.y, las.z = x + 500000, y + 4400000, z
    las.classification = np.full(n, 2, "uint8")
    las.intensity = np.arange(n) % 60000
    las.write(str(tmp_path / "a.las"))
    return tmp_path / "a.las"


def test_section_selection_changes_only_those_points(path, tmp_path):
    s = cloudedit.Session(path)
    i, along, z = s.section((500000, 4400050), (500200, 4400050), 4)
    full = laspy.read(str(path))
    want = np.flatnonzero(np.abs(np.asarray(full.y) - 4400050) < 2)
    assert abs(len(i) - len(want)) <= 2 and np.allclose(along, np.asarray(full.x)[i] - 500000, atol=.02)
    roof = cloudedit.pick(along, z, line=[(0, 105), (200, 105)])
    assert roof.sum() == (z > 105).sum() > 50
    n = s.assign(i[roof], 6)
    assert n == roof.sum() == s.changed()
    assert s.assign(i[roof], 6) == 0
    box = cloudedit.pick(along, z, shape=[(10, 99), (20, 99), (20, 101), (10, 101)])
    s.assign(i[box], cloudedit.GONE)
    assert len(s.section((500000, 4400050), (500200, 4400050), 4)[0]) == len(i) - box.sum()
    out = laspy.read(s.save(tmp_path / "b.laz").path)
    assert len(out.points) == 40_000 - box.sum()
    assert (np.asarray(out.classification) == 6).sum() == n
    kept = np.setdiff1d(np.arange(40_000), i[box])
    assert np.array_equal(np.asarray(out.intensity), np.asarray(full.intensity)[kept])       # diğer öznitelikler yerinde
    assert s.undo() == box.sum() and s.undo() == n and s.changed() == 0 and s.redo() == n


def test_map_polygon_filter_and_limits(path):
    s = cloudedit.Session(path)
    p = shapely.box(500080, 4400040, 500100, 4400060)
    i = s.inside(p)
    assert np.all(s.xyz[i, 2] + s.origin[2] > 105) and len(i) > 500
    assert s.assign(i, 6, only=[1]) == 0
    with pytest.raises(core.PaftaError):
        s.assign(i, 40)
    a, b = cloudedit.step((0, 0), (10, 0), 3)
    assert a == (0, -3) and b == (10, -3)
    assert len(s.inside(shapely.box(0, 0, 1, 1))) == 0
    assert cloud.is_cloud(core.Layer("x", path=str(path)))
