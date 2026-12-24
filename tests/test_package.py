import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely

from pafta import core, package
from pafta.core import PaftaError
from test_raster import X, Y, vec


def world(tmp_path):
    """Aynı adlı iki shapefile, bir raster, .gdb, bellekteki ve düzenlenmiş katman."""
    out = []
    for n in (1, 2):
        (tmp_path / f"d{n}").mkdir()
        core.export(vec(shapely.box(X, Y, X + n, Y + n), n=[n], ad=["Iğdır"]).gdf, tmp_path / f"d{n}" / "il.shp")
        out.append(core.open_vector(tmp_path / f"d{n}" / "il.shp"))
    with rasterio.open(tmp_path / "r.tif", "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8", crs="EPSG:5254", transform=rasterio.transform.from_origin(X, Y, 1, 1)) as d:
        d.write(np.arange(16, dtype="uint8").reshape(1, 4, 4))
    out.append(core.open_raster(tmp_path / "r.tif"))
    core.export(vec(shapely.Point(X, Y), q=[7]).gdf, tmp_path / "v.gdb", "nokta")
    out.append(core.open_vector(tmp_path / "v.gdb", "nokta"))
    out.append(vec(shapely.Point(X + 1, Y), m=[3]))
    out[0].edit(out[0].gdf.assign(n=99))
    out[1].color = "#123456"
    return out


def test_package_moves_everything(tmp_path):
    layers = world(tmp_path)
    maps = [("Bir", layers[:3], core.parse_crs("5254"), [0, 0, 1, 1]), ("İki", layers[3:], None, None)]
    size = package.pack(tmp_path / "p.paftapaket", "Iğdır: deneme", maps, [{"x": 1}], 1)
    assert size == (tmp_path / "p.paftapaket").stat().st_size and layers[1].path.endswith("il.shp") and "paket" not in layers[1].path
    for f in ("d1", "d2", "v.gdb", "r.tif"):
        (tmp_path / f).rename(tmp_path / f"eski_{f}")       # özgün dosyalar yok; paket kendi başına yetmeli
    project = package.unpack(tmp_path / "p.paftapaket", tmp_path / "yeni")
    got, missing, layouts, active = core.load_maps(project)
    assert not missing and layouts == [{"x": 1}] and active == 1 and [m[0] for m in got] == ["Bir", "İki"]
    a, b, r = got[0][1]
    assert a.gdf["n"][0] == 99 and b.gdf["n"][0] == 2 and b.gdf["ad"][0] == "Iğdır" and b.color == "#123456"
    assert rasterio.open(r.raster).read(1)[3, 3] == 15
    assert got[1][1][0].gdf["q"][0] == 7 and got[1][1][1].gdf["m"][0] == 3
    assert all(str(tmp_path / "yeni") in str(l.path) for m in got for l in m[1])
    with pytest.raises(PaftaError, match="boş değil"):
        package.unpack(tmp_path / "p.paftapaket", tmp_path / "yeni")


def test_bad_packages_are_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "k.paftapaket", "w") as z:
        z.writestr("p.pafta", "{}")
        z.writestr("../dışarı.txt", "x")
    (tmp_path / "bozuk").write_text("x")
    for f in ("k.paftapaket", "bozuk"):
        with pytest.raises(PaftaError):
            package.unpack(tmp_path / f, tmp_path / "h" / "k")
    assert not (tmp_path / "h").exists() or not list((tmp_path / "h").rglob("*.txt"))
    lost = vec(shapely.Point(X, Y))
    lost.path, lost.dirty = str(tmp_path / "yok.shp"), False
    with pytest.raises(PaftaError, match="bulunamadı"):
        package.pack(tmp_path / "z.paftapaket", "z", [("a", [lost], None, None)])
    assert not (tmp_path / "z.paftapaket").exists()


def test_layer_look_file(tmp_path):
    a, b = vec(shapely.Point(X, Y), n=["x"]), vec(shapely.Point(X, Y), k=["x"])
    a.cat_field, a.cats, a.size = "n", [["x", "#ff0000"]], 15
    package.save_style(a, tmp_path / "a.paftakatman")
    name = b.name
    assert package.load_style(b, tmp_path / "a.paftakatman") == ["n"] and b.size == 15 and b.cat_field is None and b.name == name
    c = vec(shapely.Point(X, Y), n=["x"])
    assert package.load_style(c, tmp_path / "a.paftakatman") == [] and c.feature_colors()[0] == "#ff0000"
    (tmp_path / "b").write_text("[]")
    with pytest.raises(PaftaError):
        package.load_style(c, tmp_path / "b")


@pytest.mark.parametrize("local", ["UTF-8", "cp1252"])
@pytest.mark.parametrize("ext", [e for e in core.EXPORT_DRIVERS if e != ".json"])
def test_every_export_format_reads_back(tmp_path, monkeypatch, ext, local):
    import locale
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a: local)     # Windows'un dili sonucu değiştirmemeli
    g = vec(shapely.Point(X, Y), shapely.Point(X + 5, Y), ad=["Şırnak", "Iğdır"], n=[1, 2]).gdf
    core.export(g, tmp_path / f"a{ext}")
    back = core.open_vector(tmp_path / f"a{ext}", core.list_sublayers(tmp_path / f"a{ext}")[0][0] if ext in (".gdb", ".gpkg", ".kml", ".dxf") else None).gdf
    assert len(back) == 2
    if ext != ".dxf":
        assert "Iğdır" in back[next(c for c in back.columns if c.lower() in ("ad", "name"))].tolist()


def test_old_turkish_files_open_on_any_windows(tmp_path, monkeypatch):
    import locale
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a: "cp1252")
    (tmp_path / "eski.csv").write_bytes("ad,n\nIğdır,1\n".encode("cp1254"))
    (tmp_path / "yeni.csv").write_bytes("ad,n\nIğdır,1\n".encode("utf-8"))
    for name in ("eski", "yeni"):
        assert core.open_vector(tmp_path / f"{name}.csv").gdf["ad"].tolist() == ["Iğdır"]
