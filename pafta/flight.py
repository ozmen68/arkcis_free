"""Kamera yolu: kareler arasında yumuşak geçiş, çevresinde dönme, hat boyunca uçuş, güneş saati ve video dosyası."""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import surface
from .core import PaftaError

FPS = 25
MOST = 3000         # iki dakika


def between(frames, seconds, fps=FPS):
    """frames: `Scene.state` sözlükleri; seconds: ardışık kareler arasındaki süreler. -> her video karesinin durumu"""
    if len(frames) < 2:
        raise PaftaError("Animasyon için en az iki kare ekle.")
    t = np.r_[0, np.cumsum(np.broadcast_to(np.maximum(seconds, .1), len(frames) - 1))]
    n = int(round(t[-1] * fps)) + 1
    if n > MOST:
        raise PaftaError(f"Animasyon en çok {MOST / fps:.0f} saniye olabilir; şu an {t[-1]:.0f} saniye.")
    turn, way = (np.degrees(np.unwrap(np.radians(v))) for v in ([f["turn"] for f in frames], [f["sun"][0] for f in frames]))
    rows = np.column_stack([[f["focus"] for f in frames], np.log([f["distance"] for f in frames]), turn, [f["tilt"] for f in frames], way, [f["sun"][1] for f in frames]])
    at = np.linspace(0, t[-1], n)
    if len(frames) == 2:        # yumuşak kalkış ve duruş
        u = at / t[-1]
        u = u * u * (3 - 2 * u)
        got = rows[0] * (1 - u[:, None]) + rows[1] * u[:, None]
    else:
        got = PchipInterpolator(t, rows)(at)
    return [{"focus": r[:3].tolist(), "distance": float(np.exp(r[3])), "turn": float(r[4] % 360), "tilt": float(r[5]), "sun": (float(r[6] % 360), float(r[7]))} for r in got]


def orbit(state, seconds=12.0, turns=1.0, fps=FPS):
    """Bakılan yerin çevresinde sabit hızla döner; son kare ilkine bağlanır."""
    n = max(2, int(round(seconds * fps)))
    if n > MOST:
        raise PaftaError(f"Animasyon en çok {MOST / fps:.0f} saniye olabilir.")
    return [{**state, "turn": (state["turn"] + 360 * turns * i / n) % 360} for i in range(n)]


def along(model, xy, state, seconds=20.0, height=80.0, fps=FPS):
    """Hat boyunca, zeminden `height` metre yukarıda uçar; ileriye bakar."""
    xy = np.asarray(xy, float)
    step = np.hypot(*np.diff(xy, axis=0).T)
    xy = xy[np.r_[True, step > 0]]
    s = np.r_[0, np.cumsum(step[step > 0])]
    if len(xy) < 2:
        raise PaftaError("Uçuş hattı en az iki farklı noktadan oluşmalı.")
    n = max(2, int(round(seconds * fps)))
    if n > MOST:
        raise PaftaError(f"Animasyon en çok {MOST / fps:.0f} saniye olabilir.")
    look = max(3 * height, s[-1] * .03)
    far = np.linspace(0, s[-1], n)
    where = lambda d: np.column_stack([np.interp(d, s, xy[:, i]) for i in (0, 1)])
    from scipy.ndimage import gaussian_filter1d
    last = xy[-1] + (xy[-1] - xy[-2]) / np.linalg.norm(xy[-1] - xy[-2]) * look      # hattın sonunda da ileri bakılır
    eye = gaussian_filter1d(where(far), fps * .6, axis=0, mode="nearest")
    ahead = where(np.minimum(far + look, s[-1])) + np.maximum(far + look - s[-1], 0)[:, None] / look * (last - xy[-1])
    ahead = gaussian_filter1d(ahead, fps * .8, axis=0, mode="nearest")
    o = np.array(model.origin)
    ground = gaussian_filter1d(model.height(*eye.T), fps * .8, mode="nearest") + height
    aim = gaussian_filter1d(model.height(*ahead.T), fps * .8, mode="nearest")
    d = ahead - eye
    flat = np.maximum(np.hypot(*d.T), 1e-6)
    out = []
    for i in range(n):
        drop = max(ground[i] - aim[i], flat[i] * .04)
        out.append({"focus": [*(ahead[i] - o[:2]), aim[i] - o[2]], "distance": float(np.hypot(flat[i], drop)), "turn": float(np.degrees(np.arctan2(*d[i])) % 360),
                    "tilt": float(np.degrees(np.arctan2(drop, flat[i]))), "sun": state["sun"]})
    return out


def sun_at(lon, lat, day, hour, zone=None):
    """Saat dilimine göre yerel saatte güneşin yönü ve yüksekliği (derece). zone: UTC farkı (saat); None ise bilgisayarın saat dilimi."""
    if zone is None:
        zone = (datetime(day.year, day.month, day.day) + timedelta(hours=float(hour))).astimezone().utcoffset().total_seconds() / 3600
    n = day.timetuple().tm_yday
    b = 2 * np.pi * (n - 81) / 364
    solar = hour - zone + lon / 15 + (9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)) / 60       # zaman denklemi
    up, way = surface.sun(lat, n, solar)
    return float(np.degrees(way)), float(np.degrees(up))


class Film:
    """Kareleri MP4 ya da GIF dosyasına yazar."""

    def __init__(self, path, w, h, fps=FPS):
        self.path, self.fps, self.size, self.shots, self.out = Path(path), fps, (w - w % 2, h - h % 2), [], None
        if self.path.suffix.lower() != ".gif":
            import cv2
            self.out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
            if not self.out.isOpened():
                raise PaftaError(f"Video yazılamadı: {self.path}\nBaşka bir klasör dene ya da GIF olarak kaydet.")

    def add(self, img):
        w, h = self.size
        img = np.ascontiguousarray(img[:h, :w])
        if self.out is not None:
            self.out.write(np.ascontiguousarray(img[:, :, ::-1]))
        else:
            from PIL import Image
            self.shots.append(Image.fromarray(img).quantize(200))

    def close(self, keep=True):
        try:
            if self.out is not None:
                self.out.release()
            elif keep and self.shots:
                self.shots[0].save(self.path, save_all=True, append_images=self.shots[1:], duration=round(1000 / self.fps), loop=0)
            if not keep:
                self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise PaftaError(f"Animasyon yazılamadı: {exc}") from exc
