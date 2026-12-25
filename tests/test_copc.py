import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import geopandas as gpd
import laspy
import numpy as np
import pytest
import shapely

from pafta import cloud, tools
from pafta.core import Layer, PaftaError

X, Y = 500000.0, 4400000.0


def _copc(path):
    """Tek düğümlü küçük COPC dosyası; 100 x 100 m, metrede bir nokta."""
    x, y = (a.ravel() for a in np.meshgrid(np.arange(100.0), np.arange(100.0)))
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales, h.offsets = [.01] * 3, [X, Y, 0]
    h.vlrs.append(laspy.VLR(user_id="copc", record_id=1, description="copc info", record_data=bytes(160)))
    h.add_crs(__import__("pyproj").CRS(5254))
    p = laspy.ScaleAwarePointRecord.zeros(len(x), header=h)
    p.x, p.y, p.z = X + x, Y + y, 10 + x / 10
    p.classification = np.where(x < 50, 2, 6).astype("u1")
    with laspy.open(str(path), mode="w", header=h, do_compress=True) as f:
        f.write_points(p)
    raw = bytearray(path.read_bytes())
    start = struct.unpack_from("<I", raw, 96)[0]
    table = struct.unpack_from("<q", raw, start)[0]
    page = struct.pack("<4iQii", 0, 0, 0, 0, start + 8, table - start - 8, len(x))
    at = raw.index(b"copc\0") - 2 + 54
    struct.pack_into("<5d2Q2d", raw, at, X + 50, Y + 50, 50, 50, 1.0, len(raw), len(page), 0, 0)
    path.write_bytes(bytes(raw) + page)
    return path


def _area(*box, crs=5254):
    return Layer("alan", gpd.GeoDataFrame(geometry=[shapely.box(*box)], crs=5254).to_crs(crs))


@pytest.fixture
def served(tmp_path):
    raw = _copc(tmp_path / "a.copc.laz").read_bytes()
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/a.copc.laz":
                self.send_error(404)
                return
            a, b = self.headers["Range"].removeprefix("bytes=").split("-")
            part = raw[int(a):int(b) + 1]
            seen.append(len(part))
            self.send_response(206)
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/a.copc.laz", seen
    s.shutdown()


def test_only_the_area_is_taken(tmp_path, served):
    for i, (source, crs) in enumerate([(str(tmp_path / "a.copc.laz"), 5254), (served[0], 4326)]):
        out = tmp_path / f"o{i}.laz"
        layer = tools.execute("3d_cloud_copc", {"source": source, "area": _area(X + 9.5, Y + 19.5, X + 59.5, Y + 39.5, crs=crs), "file": str(out)}, None)[0]
        g = layer.gdf
        assert len(g) == 1000 and g.crs.to_epsg() == 5254 and g["z"].min() == pytest.approx(11) and set(g["sınıf"]) == {2, 6}
        with pytest.raises(PaftaError, match="zaten var"):
            cloud.copc(source, out, _area(X, Y, X + 5, Y + 5))
    assert served[1]


def test_clear_errors(tmp_path, served):
    f, out = tmp_path / "a.copc.laz", tmp_path / "o.laz"
    with pytest.raises(PaftaError, match="dışında"):
        cloud.copc(f, out, _area(X + 5000, Y, X + 5010, Y + 9))
    with pytest.raises(PaftaError, match="404"):
        cloud.copc(served[0] + "x", out, _area(X, Y, X + 5, Y + 5))
    with pytest.raises(PaftaError, match="COPC"):
        plain = tmp_path / "d.laz"
        with laspy.open(str(plain), mode="w", header=laspy.LasHeader(point_format=6, version="1.4"), do_compress=True):
            pass
        cloud.copc(plain, out, _area(X, Y, X + 5, Y + 5))
    assert not out.exists() and not list(tmp_path.glob(".*"))
