import json
import struct

import numpy as np
import pytest
from pyproj import Transformer

from pafta import core, gltf, meshmodel
from pafta.core import PaftaError


def _glb(v, colour=(1, 0, 0), matrix=None, rtc=None):
    """Tek üçgen; v: Y yukarı köşeler"""
    v = np.asarray(v, "<f4")
    body = v.tobytes() + np.array([0, 1, 2], "<u2").tobytes() + b"\0\0"
    node = {"mesh": 0, **({"matrix": np.asarray(matrix, float).T.ravel().tolist()} if matrix is not None else {})}
    head = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [node], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [*colour, 1]}}], "buffers": [{"byteLength": len(body)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}]}
    if rtc is not None:
        head["extensions"] = {"CESIUM_RTC": {"center": list(rtc)}}
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(body)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(body), b"BIN\0") + body


TRI = [(0, 0, 0), (10, 0, 0), (0, 5, -10)]          # doğu, yukarı, -kuzey


def _set(folder, root, name="tileset.json"):
    f = folder / name
    f.write_text(json.dumps({"asset": {"version": "1.0"}, "geometricError": 100, "root": root}))
    return f


def test_replace_keeps_only_the_finest(tmp_path):
    (tmp_path / "a.glb").write_bytes(_glb(TRI))
    raw = _glb(TRI, (0, 1, 0))
    table = json.dumps({"BATCH_LENGTH": 0, "RTC_CENTER": [100, 200, 5]}).encode()
    table += b" " * (-len(table) % 8)
    (tmp_path / "b.b3dm").write_bytes(b"b3dm" + struct.pack("<6I", 1, 28 + len(table) + len(raw), len(table), 0, 0, 0) + table + raw)
    f = _set(tmp_path, {"refine": "REPLACE", "content": {"uri": "a.glb"}, "children": [{"content": {"uri": "b.b3dm"}, "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1000, 0, 0, 1]}]})
    parts, crs, origin, skipped = gltf.tileset(f)
    assert len(parts) == 1 and crs is None and skipped == 0
    np.testing.assert_allclose(parts[0][0] + origin, [(1100, 200, 5), (1110, 200, 5), (1100, 210, 10)])
    assert parts[0][3][0, 0].tolist() == [0, 255, 0]
    g = json.loads(f.read_text())
    g["root"]["refine"] = "ADD"
    f.write_text(json.dumps(g))
    assert len(gltf.tileset(f)[0]) == 2


def test_earth_centred_tiles_land_on_the_map(tmp_path):
    lon, lat, high = 32.85, 39.92, 900.0
    x, y, z = Transformer.from_crs(4979, 4978, always_xy=True).transform(lon, lat, high)
    a, b = np.radians(lon), np.radians(lat)
    m = np.eye(4)
    m[:3, 0] = -np.sin(a), np.cos(a), 0
    m[:3, 1] = -np.sin(b) * np.cos(a), -np.sin(b) * np.sin(a), np.cos(b)
    m[:3, 2] = np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)
    m[:3, 3] = x, y, z
    (tmp_path / "a.glb").write_bytes(_glb(TRI))
    f = _set(tmp_path, {"content": {"uri": "a.glb"}, "transform": m.T.ravel().tolist()})
    parts, crs, origin, _ = gltf.tileset(f)
    v = parts[0][0] + origin
    e, n = Transformer.from_crs(4326, 32636, always_xy=True).transform(lon, lat)
    assert crs.to_epsg() == 32636
    np.testing.assert_allclose(v[0, :2], [e, n], atol=.01)
    assert 860 < v[0, 2] < 870 and v[2, 2] - v[0, 2] == pytest.approx(5, abs=.01) and np.hypot(*(v[1] - v[0])[:2]) == pytest.approx(10, abs=.01)
    layer = core.open_vector(f)
    assert meshmodel.is_model(layer) and layer.name == tmp_path.name and layer.gdf.area[0] == pytest.approx(50, rel=.01)


def test_files_outside_the_model_are_not_read(tmp_path):
    (tmp_path / "gizli.glb").write_bytes(_glb(TRI))
    inner = tmp_path / "model"
    inner.mkdir()
    for uri in ("../gizli.glb", "https://example.com/a.glb", (tmp_path / "gizli.glb").as_posix(), "file:///etc/passwd"):
        with pytest.raises(PaftaError):
            gltf.tileset(_set(inner, {"content": {"uri": uri}}))


def test_foreign_glb_opens_without_a_place(tmp_path):
    f = tmp_path / "ev.glb"
    f.write_bytes(_glb(TRI, matrix=np.diag([2, 2, 2, 1])))
    layer = core.open_vector(f)
    assert layer.gdf.crs is None and layer.gdf.area[0] == pytest.approx(200)
    f.write_bytes(b"bozuk dosya")
    with pytest.raises(PaftaError):
        core.open_vector(f)


def test_loops_and_implicit_tiles_end_with_a_message(tmp_path):
    f = _set(tmp_path, {"content": {"uri": "tileset.json"}})
    with pytest.raises(PaftaError):
        gltf.tileset(f)
    with pytest.raises(PaftaError, match="örtük"):
        gltf.tileset(_set(tmp_path, {"content": {"uri": "{level}.glb"}, "implicitTiling": {}}, "b.json"))
