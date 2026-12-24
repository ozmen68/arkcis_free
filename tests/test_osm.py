import pytest

from pafta import core, edit, geocode, network, osm

XML = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6">
<node id="1" lat="39.900" lon="32.800" version="1"/>
<node id="2" lat="39.900" lon="32.810" version="1"/>
<node id="3" lat="39.900" lon="32.820" version="1"/>
<node id="4" lat="39.910" lon="32.810" version="1"/>
<node id="5" lat="39.9001" lon="32.8101" version="1"><tag k="addr:street" v="Gazi Caddesi"/><tag k="addr:housenumber" v="12"/><tag k="addr:suburb" v="Çınar"/></node>
<way id="10" version="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="highway" v="primary"/><tag k="name" v="Gazi &quot;Yeni&quot; Caddesi"/><tag k="maxspeed" v="50"/><tag k="oneway" v="yes"/></way>
<way id="11" version="1"><nd ref="2"/><nd ref="4"/><tag k="highway" v="residential"/><tag k="name" v="Dere Sokak"/></way>
<way id="12" version="1"><nd ref="4"/><nd ref="1"/><tag k="highway" v="footway"/></way>
<way id="13" version="1"><nd ref="3"/><nd ref="4"/><tag k="highway" v="tertiary"/><tag k="maxspeed" v="30 mph"/><tag k="junction" v="roundabout"/><tag k="bridge" v="yes"/></way>
<way id="14" version="1"><nd ref="1"/><nd ref="4"/><tag k="highway" v="secondary"/><tag k="ref" v="D-750"/><tag k="oneway" v="-1"/></way>
</osm>"""


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "kent.osm"
    p.write_text(XML, encoding="utf-8")
    return p


def test_roads_are_ready_for_routing(path):
    assert [n for n, _ in core.list_sublayers(path)][:2] == [osm.ROADS, osm.ADDRESSES]
    layer = core.open_vector(path, osm.ROADS)
    d = layer.gdf.set_index("osm_id")
    assert layer.geometry_name() == "Çizgi" and layer.attribution.startswith("©") and layer.name == "kent - " + osm.ROADS
    assert sorted(d.index) == ["10", "11", "13", "14"]                          # yaya yolu araç ağına girmez
    assert d["hız"].to_dict() == {"10": 50, "11": 30, "13": 48, "14": 60}
    assert d["yön"].to_dict() == {"10": "F", "11": "B", "13": "F", "14": "T"}
    assert d["ad"]["14"] == "D-750" and d["köprü"]["13"] == "yes"
    net = network.Network(layer.gdf, "time", "hız", 50, "yön")
    assert len(net.u) == 5 and len(net.components()[1]) == 1
    assert core.open_vector(path, "points").geometry_name() == "Nokta"           # özgün katmanlar da açılır


def test_addresses_feed_the_locator(path):
    layer = core.open_vector(path, osm.ADDRESSES)
    assert len(layer.gdf) == 1
    loc = geocode.Locator(layer.gdf, "yol", ["mahalle"], "no")
    state, _, _, p = loc.find("Çınar Mah. Gazi Cad. No:12")
    assert state == "Eşleşti" and p is not None


def test_source_file_is_never_written(path):
    layer = core.open_vector(path, osm.ROADS)
    before = path.read_bytes()
    with pytest.raises(core.PaftaError):
        edit.save_to_source(layer)
    assert path.read_bytes() == before
