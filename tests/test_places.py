"""Yer arama, yer imleri."""
import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS, Transformer
from shapely.geometry import Point, box

from pafta import core, places

UTM = CRS.from_epsg(32636)
ANKARA = (32.85, 39.92)


@pytest.mark.parametrize("text", [
    "39.92, 32.85", "39.92,32.85", "39,92 32,85", "39,92; 32,85", "39,92, 32,85", "39.92 32.85", "39°55'12\"K 32°51'0\"D", "39° 55′ 12″ N, 32° 51′ E",
    "K 39.92 D 32.85", "32.85D 39.92K", "39°55.2'N 32°51'E", "https://www.google.com/maps/@39.92,32.85,15z", "https://www.openstreetmap.org/#map=15/39.92/32.85"])
def test_coordinate_spellings(text):
    lon, lat, _ = places.parse_point(text)
    assert (lon, lat) == pytest.approx(ANKARA, abs=1e-6)


def test_metres_and_wrong_input():
    x, y = Transformer.from_crs(4326, UTM, always_xy=True).transform(*ANKARA)
    for text in (f"36S {x:.2f} {y:.2f}", f"{x:.2f} {y:.2f}", f"{x:.2f}, {y:.2f}".replace(".", ".")):
        assert places.parse_point(text, UTM)[:2] == pytest.approx(ANKARA, abs=1e-6)
    assert places.parse_point("-33.86, 151.2")[:2] == pytest.approx((151.2, -33.86))
    assert places.parse_point("33°51'G 151°12'D")[:2] == pytest.approx((151.2, -33.85))
    for text in ("Kızılay", "Atatürk Bulvarı 12", "https://example.com", "Ankara 06", "39.92"):
        assert places.parse_point(text, UTM) is None, text
    with pytest.raises(core.PaftaError, match="UTM"):
        places.parse_point("486000 4420000", CRS.from_epsg(4326))


def test_records_are_found_without_accents():
    l = core.Layer("mahalle", gpd.GeoDataFrame({"ad": ["Kızılay", "KIZILAY Mahallesi", "Çankaya", None], "no": [1, 2, 3, 4]}, geometry=[Point(i, i) for i in range(4)], crs=UTM))
    got = places.in_layers([l], "kızılay", UTM)
    assert [t.split("  ")[0] for t, _ in got] == ["Kızılay", "KIZILAY Mahallesi"]
    assert places.in_layers([l], "3", UTM)[0][1] == (2, 2, 2, 2)
    assert places.in_layers([l], "yok böyle", UTM) == []


def test_bookmark_survives_a_new_coordinate_system():
    m = places.bookmark("Ev ", (400000, 4400000, 401000, 4401000), UTM)
    assert places.clean([m, {"ad": "x"}, 5]) == [m] and m["ad"] == "Ev"
    back = Transformer.from_crs(4326, UTM, always_xy=True).transform_bounds(*places.extent_of(m, CRS.from_epsg(4326)))
    assert np.allclose(back, m["alan"], atol=30)
    with pytest.raises(core.PaftaError):
        places.bookmark("  ", (0, 0, 1, 1), UTM)
