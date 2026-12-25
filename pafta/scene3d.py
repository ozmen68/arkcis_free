"""3B sahne: arazi, üzerine serilen harita, yükseltilen binalar, 3B yüzler ve nokta bulutu.

`prepare` ağır hesabı arka planda yapar ve yalnızca dizi üretir; `Scene` bunları ekran kartına verir."""
import functools
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
import vtkmodules.vtkRenderingFreeType  # noqa: F401 - VTK çizim eklentileri yüklenince kaydolur
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from pyproj import CRS, Transformer
from PySide6.QtGui import QColor, QImage, QPainter
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkOutputWindow, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkRenderingCore import (vtkActor, vtkLight, vtkPolyDataMapper, vtkRenderer, vtkRenderWindow, vtkTexture,
                                         vtkWindowToImageFilter, vtkWorldPointPicker)

from . import cloud, core, meshmodel, render
from .core import PaftaError

HEIGHTS = ("yükseklik", "yukseklik", "height", "bina_yuks", "bina_yüks", "h", "building:levels", "kat", "kat_sayısı", "kat_sayisi", "kat_adedi")
FLOORS = ("kat", "kat_sayısı", "kat_sayisi", "kat_adedi", "building:levels")
MODES = {"Araziye ser": "drape", "Yükselt (bina)": "extrude", "Kendi Z değeriyle": "solid", "Gösterme": "off"}
MAX_FACES = 3_000_000
vtkOutputWindow.SetGlobalWarningDisplay(0)      # ekran bulunamadı gibi iletiler; hata olursa çizim boş kalır ve denetlenir


@dataclass
class Mesh:
    """Yüzler (üçgen), çizgiler ya da noktalar; hepsi sahne başlangıcına göre metre."""
    name: str
    points: np.ndarray
    faces: np.ndarray = None        # n × 3
    lines: list = None              # her biri köşe numaraları
    colors: np.ndarray = None       # köşe başına uint8 RGB
    uv: np.ndarray = None
    normals: np.ndarray = None
    texture: np.ndarray = None      # kaplama fotoğrafı; kendi ışığını taşır
    size: float = 3.0
    opacity: float = 1.0
    owner: object = None            # katmanın kimliği: düzenlemeden sonra yalnızca onun yüzleri yenilenir


@dataclass
class Model:
    crs: object
    origin: tuple
    extent: tuple                   # x0, y0, x1, y1 (sahne sisteminde)
    ground: np.ndarray              # kuzeyden güneye satırlar, metre
    texture: np.ndarray             # h × w × 3
    meshes: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    credit: str = ""
    known: np.ndarray = None        # yükseklik verisi olan köşeler; None: hepsi

    def height(self, x, y):
        """Sahne sistemindeki noktalarda zemin yüksekliği."""
        x0, y0, x1, y1 = self.extent
        h, w = self.ground.shape
        c, r = np.clip((np.asarray(x) - x0) / (x1 - x0) * (w - 1), 0, w - 1), np.clip((y1 - np.asarray(y)) / (y1 - y0) * (h - 1), 0, h - 1)
        c0, r0 = np.minimum(c.astype(int), w - 2), np.minimum(r.astype(int), h - 2)
        fc, fr, g = c - c0, r - r0, self.ground
        return (g[r0, c0] * (1 - fr) * (1 - fc) + g[r0, c0 + 1] * (1 - fr) * fc + g[r0 + 1, c0] * fr * (1 - fc) + g[r0 + 1, c0 + 1] * fr * fc)


def scene_crs(crs, extent):
    """Sahne için metre birimli sistem. Coğrafi ve Web Mercator haritalarda uygun UTM dilimi seçilir."""
    if crs is None:
        raise PaftaError("3B sahne için haritanın koordinat sistemi tanımlı olmalı.")
    crs = CRS(crs)
    if crs.is_projected and abs(crs.axis_info[0].unit_conversion_factor - 1) < 1e-9 and crs.to_epsg() != 3857:
        return crs
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform((extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2)
    if not np.isfinite([lon, lat]).all() or abs(lat) > 84:
        raise PaftaError("Bu görünüm 3B sahne için uygun değil. Haritada daha küçük bir yere yakınlaş.")
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + min(60, int((lon + 180) // 6) + 1))


def _terrain(dem, crs, extent, shape):
    h, w = shape
    with rasterio.open(dem.raster) as src:
        if src.crs is None:
            raise PaftaError(f"{dem.name} katmanının koordinat sistemi tanımlı olmalı.")
        x0, y0, x1, y1 = extent     # hücre merkezleri tam kenara denk gelsin
        px, py = (x1 - x0) / (w - 1), (y1 - y0) / (h - 1)
        t = from_bounds(x0 - px / 2, y0 - py / 2, x1 + px / 2, y1 + py / 2, w, h)
        with WarpedVRT(src, crs=crs.to_wkt(), transform=t, width=w, height=h, resampling=Resampling.bilinear, src_nodata=src.nodata,
                       nodata=src.nodata if src.nodata is not None else -32768.0, dtype="float32") as v:
            z = v.read(1, masked=True).astype("float64").filled(np.nan)
    if not np.isfinite(z).any():
        raise PaftaError(f"{dem.name} bu görünümü kapsamıyor. Haritada yükseklik verisinin olduğu yere git.")
    return z


def default_mode(layer):
    """(gösterim, yükseklik alanı)"""
    if layer.raster or layer.kind != "vector":
        return "drape", None
    if cloud.is_cloud(layer) or meshmodel.is_model(layer):
        return "solid", None
    g = layer.gdf
    found = next((f for n in HEIGHTS for f in layer.fields if str(f).lower() == n and core.is_number(g[f])), None)
    has_z = bool(shapely.has_z(g.geometry.values).any())
    if layer.geometry_name() == "Alan" and found is not None and not has_z:
        return "extrude", found
    if has_z and len(g):
        z = shapely.get_coordinates(g.geometry.values, include_z=True)[:, 2]
        if np.nanmin(z) < np.nanmax(z) or np.nanmax(np.abs(z)) > 0:
            return "solid", None
    return "drape", None


def _rgb(layer, n):
    names = layer.feature_colors()
    if names is None:
        c = QColor(layer.color)
        return np.tile(np.array([c.red(), c.green(), c.blue()], "uint8"), (n, 1))
    table = {k: (QColor(k).red(), QColor(k).green(), QColor(k).blue()) for k in set(map(str, names))}
    return np.array([table[str(k)] for k in names], "uint8")


def extrude(model, layer, geo, colors, value, floors):
    """Alanları zeminden yükseltir. Çatı, binanın oturduğu zeminin ortancasına göre düzdür."""
    tall = value * (3.0 if floors else 1.0)
    ok = np.isfinite(tall) & (tall > 0) & ~shapely.is_missing(geo)
    geo, tall, colors = shapely.force_2d(geo[ok]), tall[ok], colors[ok]
    bad = ~shapely.is_valid(geo)
    geo[bad] = shapely.make_valid(geo[bad])
    for _ in range(2):      # çok parçalı alanlar ve düzeltmeden çıkan karışık topluluklar
        geo, k = shapely.get_parts(geo, return_index=True)
        tall, colors = tall[k], colors[k]
    ok = (shapely.get_type_id(geo) == 3) & (shapely.area(geo) > 0)
    geo, tall, colors = geo[ok], tall[ok], colors[ok]
    if not len(geo):
        return None
    rings, who = shapely.get_rings(geo, return_index=True)
    c, r = shapely.get_coordinates(rings, return_index=True)
    if 7 * len(c) > 3 * MAX_FACES:
        raise PaftaError(f"{layer.name}: 3B için çok fazla ayrıntı var. Haritada daha küçük bir yere yakınlaş.")
    own = who[r]
    z = pd.Series(model.height(*c.T)).groupby(own)
    low, high = z.min().to_numpy() - 0.5, z.median().to_numpy() + tall
    # duvarlar: aynı halkadaki ardışık köşeler
    i = np.flatnonzero(r[1:] == r[:-1])
    p, q, o = c[i], c[i + 1], own[i]
    n, k = len(i), np.arange(len(i))
    walls = np.concatenate([np.c_[p, low[o]], np.c_[q, low[o]], np.c_[q, high[o]], np.c_[p, high[o]]])
    sides = np.concatenate([np.c_[k, k + n, k + 2 * n], np.c_[k, k + 2 * n, k + 3 * n]])
    tri, t = shapely.get_parts(shapely.constrained_delaunay_triangles(geo), return_index=True)
    top = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
    t = np.repeat(t, 3)
    return Mesh(layer.name, np.vstack([walls, np.c_[top, high[t]]]), np.vstack([sides, np.arange(len(top)).reshape(-1, 3) + 4 * n]),
                colors=np.vstack([np.tile(colors[o] * 0.86, (4, 1)), colors[t]]).astype("uint8"), opacity=layer.opacity)


def _triangles(poly):
    """3B düzlemsel bir alanı, en geniş göründüğü düzlemde üçgenler. Düşey duvarlarda da çalışır."""
    c = shapely.get_coordinates(poly.exterior, include_z=True)
    if len(c) == 4 and not len(poly.interiors):
        return c[:3]
    m = c.mean(0)
    n = np.abs(np.cross(c[:-1] - m, c[1:] - m).sum(0))
    drop = int(np.argmax(n))
    keep = [i for i in range(3) if i != drop]
    flat = shapely.Polygon(c[:, keep], [shapely.get_coordinates(r, include_z=True)[:, keep] for r in poly.interiors])
    if not flat.is_valid or flat.area <= 0:
        return np.empty((0, 3))
    tri = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(flat))).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
    every = np.vstack([c, *[shapely.get_coordinates(r, include_z=True) for r in poly.interiors]])
    order = np.lexsort(every[:, keep].T)        # üçgen köşeleri özgün köşelerdir; üçüncü ekseni oradan al
    look = {tuple(every[i, keep]): every[i, drop] for i in order}
    out = np.empty((len(tri), 3))
    out[:, keep] = tri
    out[:, drop] = [look[tuple(q)] for q in tri]
    return out


def solid(layer, geo, colors):
    """Kendi Z değerleriyle: alanlar yüz, çizgiler çizgi, noktalar nokta olur."""
    parts, own = shapely.get_parts(geo, return_index=True)
    dim = shapely.get_dimensions(parts)
    out = []
    pick = np.flatnonzero(dim == 0)
    if len(pick):
        c = shapely.get_coordinates(parts[pick], include_z=True)
        out.append(Mesh(layer.name, np.nan_to_num(c), colors=colors[own[pick]], size=max(1.5, layer.size / 1.5), opacity=layer.opacity))
    pick = np.flatnonzero(dim == 1)
    if len(pick):
        c, k = shapely.get_coordinates(parts[pick], include_z=True, return_index=True)
        cuts = np.flatnonzero(np.diff(k)) + 1
        out.append(Mesh(layer.name, np.nan_to_num(c), lines=np.split(np.arange(len(c)), cuts), colors=colors[own[pick[k]]], size=max(2.0, layer.width * 1.5),
                        opacity=layer.opacity))
    pick = np.flatnonzero(dim == 2)
    if len(pick):
        count = shapely.get_num_coordinates(parts[pick])
        easy = pick[(count == 4)]
        tri = [shapely.get_coordinates(parts[easy], include_z=True).reshape(-1, 4, 3)[:, :3].reshape(-1, 3)] if len(easy) else []
        who = [np.repeat(own[easy], 3)] if len(easy) else []
        for i in pick[count != 4]:
            t = _triangles(parts[i])
            tri.append(t)
            who.append(np.full(len(t), own[i]))
        c, w = np.nan_to_num(np.vstack(tri)), np.concatenate(who)
        if len(c) > 3 * MAX_FACES:
            raise PaftaError(f"{layer.name}: 3B için çok fazla yüz var. Haritada daha küçük bir yere yakınlaş.")
        if len(c):
            out.append(Mesh(layer.name, c, np.arange(len(c)).reshape(-1, 3), colors=colors[w], opacity=layer.opacity))
    return out


def _cloud(layer, crs, extent, most=2_000_000):
    s = cloud.sample(layer.path, most)
    xyz = s["xyz"]
    src = s["crs"] or layer.crs
    if src is not None and CRS(src) != crs:
        xyz[:, 0], xyz[:, 1] = Transformer.from_crs(src, crs, always_xy=True).transform(xyz[:, 0], xyz[:, 1])
    ok = (xyz[:, 0] >= extent[0]) & (xyz[:, 0] <= extent[2]) & (xyz[:, 1] >= extent[1]) & (xyz[:, 1] <= extent[3])
    if not ok.any():
        return None
    if layer.cat_field == "sınıf":
        look = np.full((256, 3), 150, "uint8")
        for v, c in layer.cats:
            q = QColor(c)
            look[int(float(v))] = q.red(), q.green(), q.blue()
        paint = look[s["sınıf"][ok]]
    elif s["renk"] is not None:
        paint = s["renk"][ok]
    else:
        from . import symbology
        z = xyz[ok, 2]
        low, high = np.percentile(z, (1, 99))
        paint = symbology.ramp_colors("Arazi", 256)[np.clip((z - low) / max(high - low, 1e-6) * 255, 0, 255).astype(int)]
    return Mesh(layer.name, xyz[ok], colors=paint.astype("uint8"), size=2.0)


def heights_of(gdf, value):
    """Nesnelerin metre olarak yüksekliği. value: alan adı, sabit sayı ya da None."""
    if isinstance(value, (int, float)) or not value:
        return np.full(len(gdf), float(value or 6.0))
    return pd.to_numeric(gdf[value], errors="coerce").to_numpy("float64", na_value=np.nan) * (3.0 if str(value).lower() in FLOORS else 1.0)


def layer_meshes(model, layer, mode, value):
    """Bir katmanın sahnedeki yüzleri, çizgileri ve noktaları."""
    if cloud.is_cloud(layer):
        found = [_cloud(layer, model.crs, model.extent)]
    elif meshmodel.is_model(layer):
        found = meshmodel.meshes(model, layer)
    else:
        g = layer.gdf
        geo = (g.geometry.to_crs(model.crs) if g.crs is not None else g.geometry).values
        near = np.flatnonzero(shapely.intersects(geo, shapely.box(*model.extent)))
        if not len(near):
            return []
        paint = _rgb(layer, len(g))[near]
        found = [extrude(model, layer, geo[near], paint.astype(float), heights_of(g, value)[near], False)] if mode == "extrude" else solid(layer, geo[near], paint)
    found = [m for m in found if m is not None]
    for m in found:
        m.owner = getattr(layer, "scene_owner", id(layer))
    return found


def prepare(layers, crs, extent, dem=None, modes=None, detail=512, image=2048):
    """`layers`: üstten alta. `modes`: {id(katman): (gösterim, yükseklik alanı ya da sabit değer)}"""
    crs0, work = crs, scene_crs(crs, extent)
    if CRS(crs0) != work:
        extent = Transformer.from_crs(crs0, work, always_xy=True).transform_bounds(*extent)
    x0, y0, x1, y1 = map(float, extent)
    wide, tall = x1 - x0, y1 - y0
    if not np.isfinite(extent).all() or min(wide, tall) <= 0:
        raise PaftaError("Harita görünümü 3B sahne için uygun değil.")
    if max(wide, tall) > 1_500_000:
        raise PaftaError("Görünüm 3B sahne için çok geniş (1.500 km'den büyük). Haritada yakınlaş.")
    w, h = (max(2, int(detail * min(1, wide / tall))), max(2, int(detail * min(1, tall / wide))))
    ground = np.zeros((h, w)) if dem is None else _terrain(dem, work, extent, (h, w))
    known = np.isfinite(ground)
    ground = np.where(known, ground, np.nanmin(ground))
    model = Model(work, ((x0 + x1) / 2, (y0 + y1) / 2, float(ground.min())), (x0, y0, x1, y1), ground, None, known=None if known.all() else known)
    flat, raised = [], []
    for layer in [l for l in layers if l.visible and l.kind != "table"]:
        mode, value = (modes or {}).get(id(layer)) or default_mode(layer)
        if layer.raster or mode == "drape":
            if not cloud.is_cloud(layer):
                flat.append(layer)
        elif mode != "off":
            raised.append((mode != "solid", layer, mode, value))
    # Önce kendi Z değeri olanlar: yükseklik rasteri yoksa zemin onların altına yerleşir, binalar sonra onun üzerine kurulur
    for last, layer, mode, value in sorted(raised, key=lambda r: r[0]):
        if last and dem is None and model.meshes and not model.ground.any():
            _settle(model)
        try:
            model.meshes += layer_meshes(model, layer, mode, value)
        except PaftaError as exc:
            model.errors.append(str(exc))
    if dem is None and model.meshes and not model.ground.any():
        _settle(model)
    k = image / max(wide, tall)
    img = QImage(max(2, int(wide * k)), max(2, int(tall * k)), QImage.Format_RGB888)
    img.fill(QColor("#e4e7e2"))
    p = QPainter(img)
    try:
        model.errors += render.draw_map(p, flat, work, extent, img.width(), img.height(), 1.5, selection=False)
    finally:
        p.end()
    raw = np.frombuffer(img.constBits(), "uint8").reshape(img.height(), img.bytesPerLine())
    model.texture = raw[:, :img.width() * 3].reshape(img.height(), img.width(), 3).copy()
    model.credit = " | ".join(dict.fromkeys(l.attribution for l in layers if l.visible and l.attribution))
    return model


def _settle(model):
    low = float(np.percentile(np.concatenate([m.points[:, 2] for m in model.meshes]), 1))
    model.ground[:] = low
    model.origin = (*model.origin[:2], low)


def _ground_mesh(model):
    h, w = model.ground.shape
    x0, y0, x1, y1 = model.extent
    u, v = np.meshgrid(np.linspace(0, 1, w), np.linspace(1, 0, h))
    p = np.column_stack([(x0 + u * (x1 - x0)).ravel(), (y0 + v * (y1 - y0)).ravel(), model.ground.ravel()])
    k = np.arange(h * w).reshape(h, w)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    gy, gx = np.gradient(model.ground, (y1 - y0) / (h - 1), (x1 - x0) / (w - 1))
    n = np.column_stack([-gx.ravel(), gy.ravel(), np.ones(h * w)])
    faces = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    if model.known is not None:     # yükseklik verisinin dışı boş kalır
        faces = faces[model.known.ravel()[faces].all(1)]
    return Mesh("Arazi", p, faces, uv=np.column_stack([u.ravel(), v.ravel()]),
                normals=n / np.linalg.norm(n, axis=1, keepdims=True))


def _cells(rows):
    out = vtkCellArray()
    if isinstance(rows, np.ndarray):
        n, k = rows.shape
        out.SetData(numpy_to_vtkIdTypeArray((np.arange(n + 1) * k).astype("int64"), deep=1), numpy_to_vtkIdTypeArray(rows.ravel().astype("int64"), deep=1))
    else:
        out.SetData(numpy_to_vtkIdTypeArray(np.r_[0, np.cumsum([len(r) for r in rows])].astype("int64"), deep=1),
                    numpy_to_vtkIdTypeArray(np.concatenate(rows).astype("int64"), deep=1))
    return out


def trial():
    """Küçük bir sahne çizer. Uygun sürücü yoksa bu süreç çökebilir; bu yüzden ayrı süreçte çağrılır."""
    model = Model(CRS.from_epsg(5254), (0.5, 0.5, 0.0), (0, 0, 1, 1), np.zeros((2, 2)), np.full((2, 2, 3), 200, "uint8"))
    s = Scene(check=False)
    s.load(model)
    s.reset()
    return len(np.unique(s.image(32, 32).reshape(-1, 3), axis=0)) > 1


@functools.cache
def usable():
    """OpenGL yoksa VTK hata vermeden bütün programı kapatır (Windows). Önce ayrı bir süreçte denenir."""
    if sys.platform != "win32":
        return True
    start = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "pafta"]
    try:
        return subprocess.run([*start, "--3b-dene"], cwd=Path(__file__).resolve().parents[1], timeout=60, capture_output=True,
                              creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Scene:
    """Ekran dışında çizer; `image` sonucu verir. Kamera bir odak noktasının çevresinde döner."""

    def __init__(self, check=True):
        if check and not usable():
            raise PaftaError("3B sahne açılamıyor: ekran kartının OpenGL 3.2 desteği yok ya da sürücüsü eski. Sürücüyü güncelle. "
                             "Uzak masaüstü ve sanal makinelerde de bu destek olmayabilir. Diğer 3B araçları yine çalışır.")
        self.window, self.renderer = vtkRenderWindow(), vtkRenderer()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(4)
        self.window.AddRenderer(self.renderer)
        self.renderer.SetBackground(0.93, 0.95, 0.97)
        self.renderer.SetBackground2(0.55, 0.70, 0.86)
        self.renderer.GradientBackgroundOn()
        self.renderer.SetAutomaticLightCreation(False)
        self.light = vtkLight()
        self.light.SetLightTypeToSceneLight()
        self.renderer.AddLight(self.light)
        self.model, self.actors, self.extra, self.scale = None, {}, {}, 1.0
        self.focus, self.distance, self.turn, self.tilt = [0.0, 0.0, 0.0], 1000.0, 0.0, 40.0
        self.shadows, self._map = False, None
        self.sun(315, 45)

    def close(self):
        self.window.Finalize()

    def load(self, model):
        for a in [*self.actors.values(), *self.extra.values()]:
            self.renderer.RemoveActor(a)
        self.model, self.actors = model, {}
        for i, m in enumerate([_ground_mesh(model), *model.meshes]):
            self.actors[i, m.owner] = self._actor(m, model.texture if i == 0 else None)
        for a in self.actors.values():
            self.renderer.AddActor(a)
        self.extra = {}
        self._map = None
        self.exaggerate(self.scale)

    def swap(self, owner, meshes):
        """Bir katmanın yüzlerini yenileriyle değiştirir."""
        for k in [k for k in self.actors if k[0] and k[1] == owner]:
            self.renderer.RemoveActor(self.actors.pop(k))
        self.model.meshes = [m for m in self.model.meshes if m.owner != owner] + meshes
        start = max(k[0] for k in self.actors) + 1
        for i, m in enumerate(meshes, start):
            a = self.actors[i, owner] = self._actor(m)
            a.SetScale(1, 1, self.scale)
            self.renderer.AddActor(a)
        self._map = None

    def overlay(self, name, mesh=None):
        """Seçim ve çizim önizlemesi gibi geçici çizimler; gölge düşürmez."""
        old = self.extra.pop(name, None)
        if old is not None:
            self.renderer.RemoveActor(old)
        if mesh is not None:
            a = self.extra[name] = self._actor(mesh)
            a.SetScale(1, 1, self.scale)
            a.GetProperty().LightingOff()
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-4, -4)
            a.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-4, -4)
            self.renderer.AddActor(a)

    def _actor(self, m, texture=None):
        texture = m.texture if texture is None else texture
        data, pts = vtkPolyData(), vtkPoints()
        pts.SetData(numpy_to_vtk((m.points - self.model.origin).astype("float32"), deep=1))
        data.SetPoints(pts)
        if m.faces is not None:
            data.SetPolys(_cells(m.faces))
        elif m.lines is not None:
            data.SetLines(_cells(m.lines))
        else:
            data.SetVerts(_cells(np.arange(len(m.points)).reshape(-1, 1)))
        if m.colors is not None:
            data.GetPointData().SetScalars(numpy_to_vtk(m.colors, deep=1))
        if m.normals is not None:
            data.GetPointData().SetNormals(numpy_to_vtk(m.normals.astype("float32"), deep=1))
        actor, mapper = vtkActor(), vtkPolyDataMapper()
        mapper.SetInputData(data)
        actor.SetMapper(mapper)
        look = actor.GetProperty()
        look.SetOpacity(m.opacity)
        look.SetAmbient(0.35)
        look.SetDiffuse(0.75)
        if m.faces is None:
            look.SetPointSize(m.size)
            look.SetLineWidth(m.size)
            look.LightingOff()
        elif m.normals is None:
            look.SetInterpolationToFlat()
        if m.texture is not None:
            look.LightingOff()
        if texture is not None:
            data.GetPointData().SetTCoords(numpy_to_vtk(m.uv.astype("float32"), deep=1))
            img = vtkImageData()
            h, w = texture.shape[:2]
            img.SetDimensions(w, h, 1)
            img.GetPointData().SetScalars(numpy_to_vtk(texture[::-1].reshape(-1, 3), deep=1))
            t = vtkTexture()
            t.SetInputData(img)
            t.InterpolateOn()
            t.MipmapOn()
            if m.uv.min(initial=0) < -.01 or m.uv.max(initial=1) > 1.01:
                t.RepeatOn()
            else:
                t.EdgeClampOn()
            t.SetMaximumAnisotropicFiltering(8)
            actor.SetTexture(t)
        return actor

    # --- görünüm
    def exaggerate(self, k):
        self.scale = float(k)
        for a in [*self.actors.values(), *self.extra.values()]:
            a.SetScale(1, 1, self.scale)
        self._map = None

    def sun(self, way, up):
        self.way_up = (float(way), float(up))
        a, b = np.radians(way), np.radians(up)
        self.ray = np.array([np.cos(b) * np.sin(a), np.cos(b) * np.cos(a), np.sin(b)])      # güneşe doğru
        self.light.SetPosition(*self.ray)
        self.light.SetFocalPoint(0, 0, 0)
        self._map = None

    def reset(self):
        x0, y0, x1, y1 = self.model.extent
        g = self.model.ground
        self.focus = [0.0, 0.0, float(np.median(g) - self.model.origin[2])]
        self.distance, self.turn, self.tilt = 2.0 * max(x1 - x0, y1 - y0), 0.0, 40.0

    def eye(self):
        a, b = np.radians(self.turn), np.radians(self.tilt)
        f = np.array(self.focus) * [1, 1, self.scale]
        return f, f + self.distance * np.array([-np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])

    def rotate(self, dx, dy):
        self.turn, self.tilt = (self.turn + dx) % 360, float(np.clip(self.tilt + dy, 2, 89.5))

    def pan(self, dx, dy, height):
        """Ekranda piksel kadar kaydırır; odak zeminde kalır."""
        k = 2 * self.distance * np.tan(np.radians(15)) / max(height, 1)
        a = np.radians(self.turn)
        fwd = dy * k / max(np.sin(np.radians(self.tilt)), 0.15)
        self.focus[0] += -dx * k * np.cos(a) + fwd * np.sin(a)
        self.focus[1] += dx * k * np.sin(a) + fwd * np.cos(a)
        x0, y0, x1, y1 = self.model.extent
        self.focus[0], self.focus[1] = np.clip(self.focus[0], -(x1 - x0) / 2, (x1 - x0) / 2), np.clip(self.focus[1], -(y1 - y0) / 2, (y1 - y0) / 2)
        self.focus[2] = float(self.model.height(self.focus[0] + self.model.origin[0], self.focus[1] + self.model.origin[1]) - self.model.origin[2])

    def zoom(self, k):
        x0, y0, x1, y1 = self.model.extent
        self.distance = float(np.clip(self.distance * k, 2, 8 * max(x1 - x0, y1 - y0)))

    def _camera(self):
        focus, eye = self.eye()
        if self.model is not None:      # göz arazinin altına girmesin
            o = self.model.origin
            low = (float(self.model.height(eye[0] + o[0], eye[1] + o[1])) - o[2]) * self.scale + 0.01 * self.distance
            eye[2] = max(eye[2], low)
        c = self.renderer.GetActiveCamera()
        c.SetViewAngle(30)
        c.SetPosition(*eye)
        c.SetFocalPoint(*focus)
        c.SetViewUp(0, 0, 1)
        self.renderer.ResetCameraClippingRange()

    def image(self, w, h):
        """h × w × 3 uint8, üstten alta."""
        shade = self.shadows and self.model is not None
        if shade and self._map is None:
            self._map = self._sun_map()
        self.window.SetSize(int(w), int(h))
        self._camera()
        self.window.Render()
        grab = vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.SetInputBufferTypeToRGB()
        grab.ReadFrontBufferOff()
        grab.ShouldRerenderOff()
        grab.Update()
        out = grab.GetOutput()
        cols, rows, _ = out.GetDimensions()
        img = np.ascontiguousarray(vtk_to_numpy(out.GetPointData().GetScalars()).reshape(rows, cols, -1)[::-1, :, :3])
        return self._shade(img) if shade else img

    # --- gölge: sahne bir kez güneşten çizilir; ekrandaki her nokta güneşten görünüyor mu diye o derinliğe bakılır
    def _depth(self):
        """Son çizimin derinliği (0 yakın, 1 boş), alttan üste satırlar; ve dünya -> görüntü matrisi."""
        w, h = self.window.GetSize()
        z = vtkFloatArray()
        self.window.GetZbufferData(0, 0, w - 1, h - 1, z)
        m = self.renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(w / h, 0, 1)
        return vtk_to_numpy(z).reshape(h, w).copy(), np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])

    def _sun_map(self, size=3072):
        for a in self.extra.values():
            a.VisibilityOff()
        b = np.array(self.renderer.ComputeVisiblePropBounds())
        mid, reach = (b[::2] + b[1::2]) / 2, float(np.linalg.norm(b[1::2] - b[::2])) / 2 * 1.01
        c = self.renderer.GetActiveCamera()
        self.window.SetSize(size, size)
        c.ParallelProjectionOn()
        c.SetParallelScale(reach)
        c.SetPosition(*(mid + self.ray * 2 * reach))
        c.SetFocalPoint(*mid)
        c.SetViewUp(*((0, 1, 0) if self.ray[2] > .99 else (0, 0, 1)))
        c.SetClippingRange(reach * .9, reach * 3.1)
        self.window.Render()
        found = *self._depth(), 2 * reach / size, 2.2 * reach       # hücre boyu ve derinlik aralığı (sahne birimi)
        c.ParallelProjectionOff()
        for a in self.extra.values():
            a.VisibilityOn()
        return found

    def _shade(self, img):
        seen, m, cell, deep = self._map
        z, view = self._depth()
        h, w = z.shape
        y, x = np.mgrid[:h, :w].astype("float32")
        ndc = np.stack([(x + .5) / w * 2 - 1, (y + .5) / h * 2 - 1, z, np.ones_like(z)], -1)
        p = ndc @ np.linalg.inv(view).T.astype("float64")
        p = p[..., :3] / p[..., 3:]
        # yüzün güneşe bakışı: komşu piksellerin konumundan
        near = lambda a, b: np.where((np.abs(a).sum(-1) < np.abs(b).sum(-1))[..., None], a, b)
        dx, dy = np.diff(p, axis=1, append=p[:, -1:]), np.diff(p, axis=0, append=p[-1:])
        gx, gy = near(dx, np.roll(dx, 1, 1)), near(dy, np.roll(dy, 1, 0))
        n = np.cross(gx, gy)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        face = np.clip(n @ self.ray, 0, 1)
        q = (p + n * cell * 1.5) @ m[:3, :3].T + m[:3, 3]            # paralel izdüşüm: bölme gerekmez
        size = len(seen)
        u, v = (q[..., 0] + 1) / 2 * size - .5, (q[..., 1] + 1) / 2 * size - .5
        slope = np.sqrt(1 - face**2) / np.maximum(face, .15)
        limit = q[..., 2] - (cell * (1 + 1.5 * slope)) / deep
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv, dark = u - u0, v - v0, np.zeros(z.shape)
        for a, wa in ((0, 1 - fu), (1, fu)):
            for b, wb in ((0, 1 - fv), (1, fv)):
                dark += wa * wb * (seen[np.clip(v0 + b, 0, size - 1), np.clip(u0 + a, 0, size - 1)] < limit)
        dark[z >= 1] = 0
        k = 1 - dark * (1 - .35 / (.35 + .75 * face))                # gölgede yalnızca ortam ışığı kalır
        return np.ascontiguousarray((img * k[::-1, :, None]).astype("uint8"))

    def pick(self, x, y, h):
        """Ekrandaki noktanın sahne sistemindeki x, y, z değeri; gökyüzünde None."""
        z = self.renderer.GetZ(int(x), int(h - 1 - y))
        if z >= 1:
            return None
        p = vtkWorldPointPicker()
        p.Pick(int(x), int(h - 1 - y), 0, self.renderer)
        q = p.GetPickPosition()
        o = self.model.origin
        return q[0] + o[0], q[1] + o[1], q[2] / self.scale + o[2]

    def ray_at(self, x, y, w, h):
        """Ekran noktasından çıkan ışın: başlangıç ve yön (sahne sisteminde, abartısız)."""
        focus, eye = self.eye()
        eye = np.array(self.renderer.GetActiveCamera().GetPosition())
        f = np.array(focus) - eye
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1])
        right /= max(np.linalg.norm(right), 1e-9)
        k = np.tan(np.radians(15))
        d = f + right * (2 * x / w - 1) * k * w / h + np.cross(right, f) * (1 - 2 * y / h) * k
        flat = np.array([1, 1, 1 / self.scale])
        return eye * flat + self.model.origin, d * flat

    def state(self):
        return {"focus": list(self.focus), "distance": self.distance, "turn": self.turn, "tilt": self.tilt, "sun": self.way_up}

    def restore(self, s):
        self.focus, self.distance, self.turn, self.tilt = list(s["focus"]), s["distance"], s["turn"] % 360, s["tilt"]
        if tuple(s["sun"]) != tuple(self.way_up):
            self.sun(*s["sun"])

    def export(self, path):
        """glTF: Blender, tarayıcı ve diğer 3B programlarda açılır."""
        from vtkmodules.vtkIOExport import vtkGLTFExporter
        self._camera()
        self.window.Render()
        e = vtkGLTFExporter()
        e.SetRenderWindow(self.window)
        e.SetFileName(str(path))
        e.InlineDataOn()
        e.Write()
