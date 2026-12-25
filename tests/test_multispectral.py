"""Çok bantlı drone fotoğrafları: bilinen araziden üretilmiş MicaSense ve DJI dosyaları."""
import struct

import cv2
import numpy as np
import pytest
import rasterio
from PIL import Image

from pafta import core, drone, multispectral as ms
from pafta.core import PaftaError
from test_drone import E0, F, H, K1, N0, SIDE, W, height, scene
from pyproj import Transformer

GAIN, EXPOSURE, BLACK, SUN = 2.0, .0002, 4800, 1.5            # ISO 200, 0,2 ms, W/m² nm
CAL = (2e-4, 1e-7, 2e-5)


def tiff(im, main, camera, gps):
    """Alt etiket tabloları olan en yalın TIFF (Pillow bunları TIFF'e yazmıyor). Değer: tamsayı ya da kesir listesi, metin."""
    out = bytearray(b"II*\0\0\0\0\0") + im.astype("<u2").tobytes()

    def table(tags):
        rows = b""
        for tag, v in sorted(tags.items()):
            if isinstance(v, str):
                kind, n, data = 2, len(v) + 1, v.encode() + b"\0"
            elif isinstance(v, int):
                kind, n, data = 4, 1, struct.pack("<I", v)
            else:
                kind, n, data = 5, len(v), b"".join(struct.pack("<II", round(x * 1e6), 10**6) for x in v)
            if len(data) > 4:
                out.extend(b"\0" * (len(out) % 2))
                at = len(out)
                out.extend(data)
                data = struct.pack("<I", at)
            rows += struct.pack("<HHI", tag, kind, n) + data.ljust(4, b"\0")
        out.extend(b"\0" * (len(out) % 2))
        at = len(out)
        out.extend(struct.pack("<H", len(tags)) + rows + b"\0" * 4)
        return at
    h, w = im.shape
    tags = {256: w, 257: h, 258: 16, 259: 1, 262: 1, 273: 8, 277: 1, 278: h, 279: 2 * w * h} | main | {0x8769: table(camera)}
    if gps:
        tags[0x8825] = table(gps)
    out[4:8] = struct.pack("<I", table(tags))
    return bytes(out)


def save(path, im, xmp, pos=None):
    """16 bitlik TIFF; XMP dosyanın sonuna eklenir."""
    gps = None
    if pos:
        lon, lat = Transformer.from_crs(32635, 4326, always_xy=True).transform(*pos[:2])

        def dms(v):
            return int(v), int(v % 1 * 60), (v * 60) % 1 * 60
        gps = {1: "N", 2: dms(lat), 3: "E", 4: dms(lon), 6: (float(pos[2]),)}
    raw = tiff(im, {50714: BLACK}, {0x829A: (EXPOSURE,), 0x8827: int(GAIN * 100), 0x920A: (5.0,), 0xA20E: (F * 1.02 / 5.0,), 0xA210: 4}, gps)
    path.write_bytes(raw + f'<x:xmpmeta xmlns:x="adobe:ns:meta/">{xmp}</x:xmpmeta>'.encode())


def micasense(path, value, band, group, pos=None, sun=SUN):
    """Yansıtımdan sensör değeri: reflectance() formülünün tersi."""
    h, w = value.shape
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    a, b, c = CAL
    v = value * sun / np.pi / (a / GAIN / (EXPOSURE + b * y - c * EXPOSURE * y)) * (1 - .2 * ((x / w - .5)**2 + (y / h - .5)**2))
    shade = "0,0,1,0,2,0,0,1,0,2", (1 - .1, .2, -.2, .2, -.2)
    xmp = (f"<Camera:BandName>{band}</Camera:BandName><M:CaptureId>{group}</M:CaptureId><M:RadiometricCalibration><rdf:Seq>" +
           "".join(f"<rdf:li>{k}</rdf:li>" for k in CAL) + f"</rdf:Seq></M:RadiometricCalibration><DLS:HorizontalIrradiance>{sun * 100}</DLS:HorizontalIrradiance>"
           f"<Camera:VignettingPolynomial2DName>{shade[0]}</Camera:VignettingPolynomial2DName><Camera:VignettingPolynomial2D>{','.join(map(str, shade[1]))}</Camera:VignettingPolynomial2D>")
    save(path, np.clip(v * 65535 + BLACK, 0, 65535).astype("uint16"), xmp, pos)


def test_micasense_values_come_back(tmp_path):
    want = np.linspace(.05, .6, 240 * 320).reshape(240, 320)
    micasense(tmp_path / "IMG_0001_4.tif", want, "NIR", "x")
    s = ms.read_shot(tmp_path / "IMG_0001_4.tif")
    assert (s.band, s.maker, s.group, s.gain) == ("nir", "MicaSense", "x", GAIN) and s.calibrated and np.isclose(s.focal, F * 1.02, rtol=1e-3)
    assert np.abs(ms.reflectance(s) - want).max() < .002


def test_dji_formula_without_light_sensor_and_plain_files(tmp_path):
    im = np.full((200, 300), 20000, "uint16")
    save(tmp_path / "DJI_0001_MS_NIR.TIF", im, 'drone-dji:SensorGain="2.0" drone-dji:ExposureTime="1000" drone-dji:SensorGainAdjustment="1.25" drone-dji:Irradiance="4000" '
         'drone-dji:BlackLevel="4096" drone-dji:VignettingData="1e-4, 0, 0, 0, 0, 0" drone-dji:CalibratedOpticalCenterX="150" drone-dji:CalibratedOpticalCenterY="100" drone-dji:CaptureUUID="k"')
    s = ms.read_shot(tmp_path / "DJI_0001_MS_NIR.TIF")
    assert (s.band, s.maker, s.group) == ("nir", "DJI", "k") and np.isclose(s.sun, 3200)
    base = (20000 - BLACK) / 65535 / (2 * .001) / 3200
    r = ms.reflectance(s)
    assert np.isclose(r[100, 150], base, rtol=1e-5) and np.isclose(r[100, 250], base * 1.01, rtol=1e-5)
    save(tmp_path / "A_G.tif", im, "")
    plain = ms.read_shot(tmp_path / "A_G.tif")
    assert plain.band == "green" and not plain.calibrated and np.isfinite(ms.reflectance(plain)).all()
    Image.fromarray(np.zeros((50, 50, 3), "uint8")).save(tmp_path / "renkli.tif")
    Image.fromarray(np.zeros((50, 50, 3), "uint8")).save(tmp_path / "renkli.jpg")
    assert ms.read_shot(tmp_path / "renkli.tif") is None and ms.read_shot(tmp_path / "renkli.jpg") is None
    assert not ms.looks_multispectral([tmp_path / "renkli.tif", tmp_path / "renkli.jpg"]) and ms.looks_multispectral([tmp_path / "A_G.tif"])
    with pytest.raises(PaftaError, match="bulunamadı"):
        ms.prepare([tmp_path / "renkli.jpg"])
    with pytest.raises(PaftaError, match="en az iki bant"):
        ms.prepare([tmp_path / "A_G.tif"])


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    """Üç bant, 15 çekim. Kırmızı ve kızılötesi mercek kaymış ve hafifçe dönmüştür."""
    folder, r = tmp_path_factory.mktemp("bantlar"), np.random.default_rng(1)
    tone = scene().astype("f4").mean(-1)
    tone = (tone - tone.min()) / (tone.max() - tone.min())
    n = tone.shape[0]
    crop = np.zeros((n, n), "f4")
    crop[:, n // 2:] = 1                                            # doğu yarısı ekili
    land = {"Green": .08 + .1 * tone, "Red": np.where(crop, .03, .2) * (.6 + .8 * tone), "NIR": np.where(crop, .5, .25) * (.7 + .6 * tone)}
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    turn = {"Green": (0, 0, 0), "Red": (14, -9, .004), "NIR": (-11, 16, -.006)}
    for i in range(3):
        for j in range(5):
            x, y, z = 45 + 18 * (j if i % 2 == 0 else 4 - j), 50 + 28 * i, 170 + r.normal()
            R = drone.rodrigues(r.normal(0, .04, 3)[None])[0] @ np.diag([1, -1, -1.0])
            light = 1 + .15 * r.uniform(-1, 1)
            for k, (band, (dx, dy, a)) in enumerate(turn.items(), 1):
                uu, vv = u - W / 2, v - H / 2
                q = np.column_stack([(np.cos(a) * uu - np.sin(a) * vv + W / 2 + dx).ravel(), (np.sin(a) * uu + np.cos(a) * vv + H / 2 + dy).ravel()])
                d = np.column_stack([drone.normal(None, (F, (W - 1) / 2, (H - 1) / 2, K1, 0), q), np.ones(W * H)]) @ R
                t = np.full(len(d), 70.0)
                for _ in range(25):
                    t = (height(x + d[:, 0] * t, y + d[:, 1] * t) - z) / d[:, 2]
                m = n / SIDE
                im = cv2.remap(land[band].astype("f4"), ((x + d[:, 0] * t) * m).reshape(H, W).astype("f4"), ((SIDE - y - d[:, 1] * t) * m).reshape(H, W).astype("f4"), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
                micasense(folder / f"IMG_{i}{j}_{k}.tif", im, band, f"c{i}{j}", (E0 + x, N0 + y, z), SUN * light)
    return folder


def test_flight_gives_aligned_reflectance_and_ndvi(flight, tmp_path):
    layers, s = drone.process(sorted(flight.glob("*.tif")), tmp_path, quality="Hızlı önizleme")
    assert s.bands == ["green", "red", "nir"] and len(s.used) == 15
    assert max(m.error for m in s.match.values()) < .5
    names = [l.name for l in layers]
    assert any("NDVI" in n for n in names), names
    with rasterio.open(tmp_path / "ortofoto.tif") as d:
        a, t = d.read(), d.transform
        assert d.descriptions == ("Yeşil", "Kırmızı", "Yakın kızılötesi")
    with rasterio.open(tmp_path / "ndvi.tif") as d:
        nd = d.read(1, masked=True).filled(np.nan)
    rows, cols = np.mgrid[:nd.shape[0], :nd.shape[1]]
    x, y = t.c + (cols + .5) * t.a - E0, t.f + (rows + .5) * t.e - N0
    bare, green = ((x > lo) & (x < hi) & (y > 50) & (y < 105) for lo, hi in ((50, 74), (86, 110)))
    assert np.isfinite(nd[bare | green]).mean() > .95
    assert abs(np.nanmean(nd[green]) - (.5 - .03) / .53) < .03 and abs(np.nanmean(nd[bare]) - .05 / .45) < .04
    assert abs(np.nanmean(a[2][green]) - .5) < .04                 # kızılötesi yansıtım
    assert any(l.kind == "vector" for l in layers) and all(isinstance(l, core.Layer) for l in layers)
