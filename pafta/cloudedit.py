"""Nokta bulutunu elle düzenleme: kesitte ya da haritada seçilen noktaların sınıfını değiştirir ya da siler.

Özgün dosya değişmez; düzeltmeler bellekte tutulur ve yeni dosyaya yazılır."""
import numpy as np
import shapely
import shapely.affinity

from . import cloud
from .core import PaftaError

MOST = 60_000_000
GONE = 255              # silinen nokta
CELL = 10.0             # arama kutusunun kenarı (m)


class Session:
    def __init__(self, path):
        self.path = str(path)
        with cloud._reader(path) as f:
            n, header = f.header.point_count, f.header
            if n > MOST:
                raise PaftaError(f"Bu dosyada {n / 1e6:.0f} milyon nokta var; elle düzenleme en çok {MOST // 1_000_000} milyon noktayla çalışır. Önce “Noktaları kes ve süz” aracıyla çalışacağın yeri ayır.")
            if not n:
                raise PaftaError("Dosyada nokta yok.")
            self.top = 255 if header.point_format.id >= 6 else 31
            self.origin = np.floor(np.array(header.mins, "float64"))
            self.xyz, self.kind = np.empty((n, 3), "float32"), np.empty(n, "uint8")
            at = 0
            for p in f.chunk_iterator(cloud.CHUNK):
                self.xyz[at:at + len(p)] = cloud._xyz(p) - self.origin
                self.kind[at:at + len(p)] = np.asarray(p.classification)
                at += len(p)
        self.first = self.kind.copy()
        self.done, self.undone = [], []
        self._index()

    def _index(self):
        """Noktaları kutulara göre sıralar: kesit alırken yalnızca yakındaki kutulara bakılır."""
        high = self.xyz[:, :2].max(0)
        self.cell = max(CELL, float(np.sqrt(max(high[0], 1) * max(high[1], 1) / 4e6)))
        self.nx, self.ny = (int(v // self.cell) + 1 for v in high)
        box = (self.xyz[:, 1] // self.cell).astype("int64") * self.nx + (self.xyz[:, 0] // self.cell).astype("int64")
        self.order = np.argsort(box, kind="stable").astype("uint32")
        self.start = np.r_[0, np.cumsum(np.bincount(box, minlength=self.nx * self.ny))]

    def bounds(self):
        a, b = self.xyz[:, :2].min(0) + self.origin[:2], self.xyz[:, :2].max(0) + self.origin[:2]
        return (*map(float, a), *map(float, b))

    def inside(self, shape):
        """Haritada verilen alanın içindeki (silinmemiş) noktalar."""
        shape = shapely.affinity.translate(shape, -self.origin[0], -self.origin[1])
        if shape.is_empty:
            return np.empty(0, "int64")
        x0, y0, x1, y1 = shape.bounds
        c0, r0, c1, r1 = max(0, int(x0 // self.cell)), max(0, int(y0 // self.cell)), min(self.nx - 1, int(x1 // self.cell)), min(self.ny - 1, int(y1 // self.cell))
        if c1 < c0 or r1 < r0:
            return np.empty(0, "int64")
        shapely.prepare(shape)
        cells = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)] if (r1 - r0 + 1) * (c1 - c0 + 1) <= 200_000 else None
        if cells is None:
            pool = np.arange(len(self.kind))
        else:
            rc = np.array(cells)
            boxes = shapely.box(rc[:, 1] * self.cell, rc[:, 0] * self.cell, (rc[:, 1] + 1) * self.cell, (rc[:, 0] + 1) * self.cell)
            near = rc[shapely.intersects(shape, boxes)]
            at = near[:, 0] * self.nx + near[:, 1]
            pool = np.concatenate([self.order[self.start[i]:self.start[i + 1]] for i in at] or [np.empty(0, "uint32")]).astype("int64")
        pool = pool[self.kind[pool] != GONE]
        return np.sort(pool[shapely.contains_xy(shape, self.xyz[pool, 0].astype("float64"), self.xyz[pool, 1].astype("float64"))])

    def section(self, a, b, width):
        """a-b hattı boyunca `width` genişliğinde kesit: (nokta sırası, hat boyunca uzaklık, yükseklik)."""
        a, b = np.asarray(a, "float64"), np.asarray(b, "float64")
        long = float(np.hypot(*(b - a)))
        if long < .5 or width <= 0:
            raise PaftaError("Kesit hattı en az yarım metre, genişlik sıfırdan büyük olmalı.")
        u = (b - a) / long
        i = self.inside(band(a, b, width))
        s = (self.xyz[i, :2] + self.origin[:2] - a) @ u
        return i, s, self.xyz[i, 2] + self.origin[2]

    def assign(self, points, kind, only=None):
        """Noktalara sınıf verir. only: yalnızca bu sınıftakiler. Değişen nokta sayısını döndürür."""
        if kind != GONE and not 0 <= kind <= self.top:
            raise PaftaError(f"Bu dosya biçiminde sınıf numarası 0 ile {self.top} arasında olmalı.")
        points = np.asarray(points, "int64")
        old = self.kind[points]
        ok = old != kind
        if only is not None:
            ok &= np.isin(old, only)
        points = points[ok]
        if len(points):
            self.done.append((points.astype("uint32"), old[ok]))
            self.undone.clear()
            self.kind[points] = kind
        return len(points)

    def _swap(self, source, target):
        if not source:
            return 0
        i, old = source.pop()
        target.append((i, self.kind[i].copy()))
        self.kind[i] = old
        return len(i)

    def undo(self):
        return self._swap(self.done, self.undone)

    def redo(self):
        return self._swap(self.undone, self.done)

    def changed(self):
        return int((self.kind != self.first).sum())

    def save(self, out):
        at, kind = 0, self.kind.copy()          # yazarken düzenleme sürerse dosya karışmasın

        def change(p):
            nonlocal at
            part = kind[at:at + len(p)]
            at += len(p)
            keep = part != GONE
            p = p[keep]
            p.classification = part[keep]
            return p
        return cloud._copy(self.path, out, change)


def band(a, b, width):
    a, b = np.asarray(a, "float64"), np.asarray(b, "float64")
    u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    n = np.array([-u[1], u[0]]) * width / 2
    return shapely.Polygon([a + n, b + n, b - n, a - n])


def step(a, b, width, way=1):
    """Kesiti kendi genişliği kadar yana kaydırır: bütün alan şerit şerit gezilir."""
    a, b = np.asarray(a, "float64"), np.asarray(b, "float64")
    u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    n = np.array([u[1], -u[0]]) * width * way
    return tuple(a + n), tuple(b + n)


def pick(s, z, shape=None, line=None, above=True):
    """Kesitte seçim: kapalı şeklin içi ya da kırık çizginin üstü/altı (çizginin iki ucu arasında)."""
    if shape is not None:
        poly = shapely.Polygon(shape)
        poly = poly if poly.is_valid else shapely.make_valid(poly)
        return shapely.contains_xy(poly, s, z)
    line = np.asarray(sorted(line), "float64")
    at = np.interp(s, line[:, 0], line[:, 1])
    ok = (s >= line[0, 0]) & (s <= line[-1, 0])
    return ok & ((z > at) if above else (z < at))
