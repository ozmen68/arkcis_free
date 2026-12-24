import cv2
import numpy as np
import pytest
import rasterio
import shapely
from PIL import Image
from pyproj import Transformer
from scipy import ndimage

from pafta import core, drone
from pafta.core import PaftaError

E0, N0, SIDE, W, H, F, K1 = 500_000.0, 4_400_000.0, 160.0, 900, 675, 750.0, -.06


def height(x, y):
    return 8 * np.sin(x / 30) * np.cos(y / 25) + 100


def scene(seed=0):
    r = np.random.default_rng(seed)
    tone = sum(ndimage.zoom(r.normal(size=(n, n)), 2400 / n, order=1) * a for n, a in ((30, 12), (150, 14), (600, 22), (1200, 20)))
    c = np.clip(np.stack([tone + 120, tone * .8 + 130, tone * .9 + 100], -1), 0, 255).astype("u1")
    return c


def write(path, im, x, y, z, focal35):
    lon, lat = Transformer.from_crs(32635, 4326, always_xy=True).transform(x, y)

    def dms(v):
        d = int(v)
        m = int((v - d) * 60)
        return d, m, round(((v - d) * 60 - m) * 60, 5)
    e = Image.Exif()
    e[0x0110] = "Deneme"
    e.get_ifd(0x8769).update({0xA405: focal35})
    e.get_ifd(0x8825).update({1: "N", 2: dms(lat), 3: "E", 4: dms(lon), 5: b"\x00", 6: float(z)})
    Image.fromarray(im).save(path, quality=95, exif=e)


def fly(folder, lines=3, shots=5, noise=1.0, seed=1):
    """Bilinen kameralarla bilinen araziyi fotoğraflar."""
    r, tex, out = np.random.default_rng(seed), scene(), {}
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    q = np.column_stack([u.ravel(), v.ravel()])
    ray = np.column_stack([drone.normal(None, (F, (W - 1) / 2, (H - 1) / 2, K1, 0), q), np.ones(W * H)])
    for i in range(lines):
        for j in range(shots):
            x, y, z = 45 + 18 * (j if i % 2 == 0 else shots - 1 - j), 50 + 28 * i, 170 + r.normal()
            tilt = r.normal(0, .04, 3)
            R = drone.rodrigues(tilt[None])[0] @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
            d = ray @ R
            t = np.full(len(d), 70.0)
            for _ in range(25):
                t = (height(x + d[:, 0] * t, y + d[:, 1] * t) - z) / d[:, 2]
            gx, gy = x + d[:, 0] * t, y + d[:, 1] * t
            m = 2400 / SIDE
            im = cv2.remap(tex, (gx * m).reshape(H, W).astype("f4"), ((SIDE - gy) * m).reshape(H, W).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            im = np.clip(im * (1 + .1 * r.uniform(-1, 1)), 0, 255).astype("u1")
            name = f"ışık_{i}{j}.jpg"
            n = r.normal(size=3) * noise
            write(folder / name, im, E0 + x + n[0], N0 + y + n[1], z + n[2], round(F * 1.04 / W * 36, 2))
            out[name] = (np.array([x, y, z]), R)
    return out, tex


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    folder = tmp_path_factory.mktemp("uçuş")
    return folder, *fly(folder)


def control(folder, truth, spots):
    rows = ["EPSG:32635"]
    for n, (x, y) in enumerate(spots):
        for name, (c, R) in truth.items():
            p, z = drone.project(R[None], c[None], np.array([[F, (W - 1) / 2, (H - 1) / 2, K1, 0]]), np.array([[x, y, height(x, y)]]))
            if 10 < p[0, 0] < W - 10 and 10 < p[0, 1] < H - 10:
                rows.append(f"{E0 + x:.3f} {N0 + y:.3f} {height(x, y):.3f} {p[0, 0]:.2f} {p[0, 1]:.2f} {name} N{n}")
    path = folder / "kontrol.txt"
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def test_whole_flight_with_control_points(flight, tmp_path):
    folder, truth, tex = flight
    gcp = control(tmp_path, truth, [(50, 55), (110, 55), (80, 80), (50, 105), (110, 105)])
    layers, s = drone.process(list(folder.glob("*.jpg")), tmp_path, quality="Hızlı önizleme", control=gcp)
    assert len(s.used) == 15 and s.error < 1 and s.crs.to_epsg() == 32635
    assert s.K[0, 0] == pytest.approx(F, rel=.01) and s.K[0, 3] == pytest.approx(K1, abs=.02)
    move = [np.linalg.norm(p.C + s.origin - (truth[p.name][0] + [E0, N0, 0])) for p in s.used]
    assert max(move) < .4
    with rasterio.open(tmp_path / "yuzey_modeli.tif") as f:
        z = f.read(1, masked=True)
        c, r = np.meshgrid(np.arange(f.width), np.arange(f.height))
        x, y = f.transform.c + (c + .5) * f.transform.a - E0, f.transform.f + (r + .5) * f.transform.e - N0
        mid = (x > 45) & (x < 115) & (y > 50) & (y < 110)
        d = (z - height(x, y))[mid]
        assert d.count() > .97 * mid.sum() and abs(np.ma.median(d)) < .1 and np.ma.median(abs(d)) < .15
    with rasterio.open(tmp_path / "ortofoto.tif") as f:
        im = f.read()
        c, r = np.meshgrid(np.arange(f.width), np.arange(f.height))
        x, y = f.transform.c + (c + .5) * f.transform.a - E0, f.transform.f + (r + .5) * f.transform.e - N0
        want = cv2.remap(tex, (x * 15).astype("f4"), ((SIDE - y) * 15).astype("f4"), cv2.INTER_LINEAR)
        mid = (x > 55) & (x < 105) & (y > 55) & (y < 105)
        rows, cols = np.nonzero(mid)
        cut = slice(rows.min(), rows.max()), slice(cols.min(), cols.max())
        a, b = im[1][cut].astype("f4"), want[..., 1][cut].astype("f4")
        assert (im[3][cut] == 255).mean() > .99
        shift, score = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
        assert np.hypot(*shift) * f.transform.a < .1 and np.corrcoef(a.ravel(), b.ravel())[0, 1] > .8
    names = [l.name for l in layers]
    assert names == ["Ortofoto", "Yüzey modeli", "Fotoğraf konumları", "Drone raporu", "Kontrol noktaları"]
    cloud = core.open_vector(tmp_path / "nokta_bulutu.laz")
    assert len(cloud.gdf) > 20_000
    with pytest.raises(PaftaError, match="zaten var"):
        drone.process(list(folder.glob("*.jpg")), tmp_path)


def test_gps_only_keeps_the_place(flight):
    folder, truth, _ = flight
    s = drone.Survey(list(folder.glob("*.jpg")), quality="Hızlı önizleme").align()
    move = np.array([p.C + s.origin - (truth[p.name][0] + [E0, N0, 0]) for p in s.used])
    assert len(s.used) == 15 and np.abs(np.median(move, 0)).max() < 1.5
    assert dict(s.summary().values)["Yeniden izdüşüm hatası (piksel)"] < 1


def test_clear_errors(flight, tmp_path):
    folder, truth, _ = flight
    files = sorted(folder.glob("*.jpg"))
    with pytest.raises(PaftaError, match="üç fotoğraf"):
        drone.Survey(files[:2])
    with pytest.raises(PaftaError, match="tek bir hat"):
        drone.Survey(files[:5])
    for n in range(4):
        Image.fromarray(np.zeros((60, 80, 3), "u1")).save(tmp_path / f"{n}.jpg")
    with pytest.raises(PaftaError, match="EXIF"):
        drone.Survey(list(tmp_path.glob("*.jpg")))
    (tmp_path / "k.txt").write_text("1 2 x")
    with pytest.raises(PaftaError, match="1. satırı"):
        drone.Survey(files, control=tmp_path / "k.txt")


def test_adjustment_recovers_a_known_block():
    r = np.random.default_rng(0)
    X = np.column_stack([r.uniform(0, 100, (300, 2)), r.uniform(0, 10, 300)])
    C = np.array([(x, y, 80.0) for x in (20, 50, 80) for y in (30, 70)])
    R = drone.rodrigues(r.normal(0, .05, (6, 3))) @ np.diag([1, -1, -1.0])
    K = np.array([[1000, 500, 400, -.05, .01]])
    cam, pt = (v.ravel() for v in np.meshgrid(np.arange(6), np.arange(300)))
    uv, _ = drone.project(R[cam], C[cam], K[np.zeros(len(cam), int)], X[pt])
    start = K * [1.03, 1, 1, 0, 0]
    out = drone.adjust(drone.rodrigues(r.normal(0, .01, (6, 3))) @ R, C + r.normal(0, .5, (6, 3)), start, np.zeros(6, int), X + r.normal(0, .5, X.shape), (cam, pt, uv),
                       (C, np.full((6, 3), 10.0)), None, 60)
    assert np.hypot(*out[4].T).max() < .5 and np.abs(out[1] - C).max() < .3


def test_dialog_runs_and_can_be_stopped(flight, tmp_path):
    from pafta import droneui
    from test_stats import app
    from pafta.window import MainWindow
    import time
    w = MainWindow()
    errors = []
    w.error = errors.append

    def wait():
        t = time.time()
        while (w._job or w.canvas.busy) and time.time() - t < 90:
            app.processEvents()
            time.sleep(.01)
        app.processEvents()
    d = droneui.DroneDialog(w)
    d.start()
    assert "fotoğrafları seç" in errors.pop()
    d.set_files(flight[0].glob("*.jpg"))
    d.out.setText(str(tmp_path))
    d.quality.setCurrentIndex(0)
    d.crs.setText("5254")
    d.cloud.setChecked(False)
    d.start()
    wait()
    assert not errors and w.layers[0].name == "Ortofoto" and w.layers[0].crs.to_epsg() == 5254 and not (tmp_path / "nokta_bulutu.laz").exists()
    (tmp_path / "b").mkdir()
    keep = w.run
    w.run = lambda *a, cancel=None, **k: (cancel(), keep(*a, cancel=cancel, **k))
    droneui.run(w, d.files, tmp_path / "b", quality="Hızlı önizleme")
    wait()
    assert errors == ["İşlem durduruldu."]
    w.modified = False
    w.close()
