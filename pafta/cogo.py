"""Sayısal çizim: yazılan koordinat, kenar ve açıdan köşe üretir. Açılar grad, semt kuzeyden saat yönüne.

Yazım (sayılar boşluk ya da ; ile ayrılır, ondalık virgül de olur):
  500100,25 4400200,50   koordinat: Y (sağa) X (yukarı)
  @12,5 -3               son noktadan Y ve X farkı
  25,5<100               kenar ve semt
  25,5<+100              kenar ve son kenardan sağa dönüş (- sola)
  dik 12 3,5             son kenarın başından dik ayak ve dik boy (sağ artı)
  yay                    son üç noktadan geçen yay
  geri, kapat, bitir"""
import math
import re

import numpy as np

from .core import PaftaError

HELP = ("Örnekler:\n500100,25 4400200,50 : koordinat (Y sağa, X yukarı)\n@12,5 -3 : son noktadan Y ve X farkı\n25,5<100 : kenar ve semt (grad)\n"
        "25,5<+100 : kenar ve sağa dönüş açısı (sola için -)\ndik 12 3,5 : son kenara göre dik ayak ve dik boy (sağ artı)\nyay : son üç noktadan yay geçirir\ngeri, kapat, bitir")


def _number(t):
    try:
        v = float(t.strip().replace(",", "."))
    except ValueError:
        raise PaftaError(f"“{t.strip()}” sayı değil.\n{HELP}") from None
    if not math.isfinite(v):
        raise PaftaError(f"“{t.strip()}” sayı değil.")
    return v


def _two(text):
    parts = [p for p in re.split(r"[;\s]+", text.strip()) if p]
    if len(parts) != 2:
        raise PaftaError(f"İki sayı bekleniyordu: “{text.strip()}”\n{HELP}")
    return _number(parts[0]), _number(parts[1])


def direction(grad):
    a = math.radians(grad * .9)
    return np.array([math.sin(a), math.cos(a)])


def arc(a, b, c, error=.002):
    """a'dan b üzerinden c'ye giden yayın ara noktaları (b ve c dahil); kirişin yaydan sapması en çok `error` metredir."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    p, q = b - a, c - a
    cross = p[0] * q[1] - p[1] * q[0]
    if abs(cross) < 1e-9 * max(1e-9, float(np.hypot(*p) * np.hypot(*q))):
        raise PaftaError("Son üç nokta aynı doğru üzerinde; yay geçmez.")
    o = np.array([q[1] * (p @ p) - p[1] * (q @ q), p[0] * (q @ q) - q[0] * (p @ p)]) / (2 * cross)
    r = float(np.hypot(*o))
    ang = [math.atan2(*(v - o)[::-1]) for v in (np.zeros(2), p, q)]
    turn = 1 if cross > 0 else -1
    first, whole = ((ang[1] - ang[0]) * turn) % (2 * math.pi), ((ang[2] - ang[0]) * turn) % (2 * math.pi)
    step = 2 * math.acos(max(-1.0, 1 - min(error, r / 2) / r))
    out = []
    for lo, hi, end in ((0, first, b), (first, whole, c)):
        n = max(1, math.ceil((hi - lo) / step))
        t = ang[0] + turn * (lo + (hi - lo) * np.arange(1, n) / n)
        out += [tuple(v) for v in np.column_stack([np.cos(t), np.sin(t)]) * r + o + a] + [tuple(end)]
    return out


def command(text, points):
    """Komutu uygular: (yeni nokta listesi, bitti mi). `points`: katman koordinatında, şimdiye kadarki köşeler."""
    t = text.strip()
    pts = [tuple(map(float, p)) for p in points]
    word = t.lower().replace("i̇", "i")
    if not t:
        raise PaftaError(HELP)
    if word in ("bitir", "b"):
        return pts, True
    if word in ("kapat", "k"):
        if len(pts) < 3:
            raise PaftaError("Kapatmak için en az üç nokta gerekir.")
        return [*pts, pts[0]], True
    if word in ("geri", "g"):
        return pts[:-1], False
    if word == "yay":
        if len(pts) < 3:
            raise PaftaError("Yay için önce üç nokta gir: başlangıç, yay üzerinde bir nokta, bitiş.")
        return pts[:-2] + arc(*pts[-3:]), False

    def last(n=1):
        if len(pts) < n:
            raise PaftaError("Önce ilk noktayı koy: haritaya tıkla ya da koordinatını yaz." if n == 1 else "Bunun için önce bir kenar çiz.")
        return np.array(pts[-n:])
    if word.startswith("dik"):
        foot, height = _two(t[3:])
        a, b = last(2)
        d = (b - a) / np.hypot(*(b - a))
        return [*pts, tuple(a + d * foot + np.array([d[1], -d[0]]) * height)], False
    if t.startswith("@"):
        return [*pts, tuple(last()[0] + _two(t[1:]))], False
    if "<" in t:
        length, angle = t.split("<", 1)
        length, turn = _number(length), angle.strip()[:1] in ("+", "-")
        if length <= 0:
            raise PaftaError("Kenar uzunluğu sıfırdan büyük olmalı.")
        grad = _number(angle)
        if turn:
            a, b = last(2)
            grad += math.degrees(math.atan2(*(b - a))) / .9
        return [*pts, tuple(last()[0] + direction(grad) * length)], False
    y, x = _two(t)
    return [*pts, (y, x)], False
