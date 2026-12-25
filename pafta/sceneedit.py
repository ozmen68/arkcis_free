"""3B sahnede seçim, çizim ve düzenleme. Değişiklik haritadaki katmanın kendisine yazılır; geri al ikisinde de çalışır."""
import numpy as np
import shapely
from pyproj import CRS, Transformer
from PySide6.QtCore import QObject, Qt

from . import cloud, core, edit, meshmodel, scene3d

FIELD = "yükseklik"
MODES = [("gez", "Gez", "Sol tuş döndürür, sağ tuş kaydırır, tekerlek yakınlaştırır. Tıklanan yerin koordinatı görünür."),
         ("sec", "Seç", "Bir binaya, çizgiye ya da noktaya tıkla. Ctrl ile birden çok nesne seçilir. Delete siler."),
         ("bina", "Bina çiz", "Tabanın köşelerine sırayla tıkla. Shift basılıyken köşeler dik açılı olur. Enter ya da çift tık bitirir, Backspace son köşeyi siler, Esc vazgeçer."),
         ("cizgi", "3B çizgi", "Yüzeyde noktalara tıkla; çizgi arazinin ve çatıların yüksekliğini alır. Enter ya da çift tık bitirir."),
         ("nokta", "3B nokta", "Tıklanan yere, yüzeyin yüksekliğiyle nokta koyar."),
         ("tasi", "Taşı", "Nesneyi yerde sürükle. Birden çok seçiliyse hepsi birlikte taşınır."),
         ("boy", "Yükselt", "Nesneyi yukarı ya da aşağı sürükle. Binanın yüksekliği, diğer nesnelerin kotu değişir.")]


class Editor(QObject):
    """`win`: sahne penceresi; katman satırları (`win.rows`) gösterim biçimini verir."""

    def __init__(self, win):
        super().__init__(win)
        self.win, self.scene, self.view, self.host = win, win.scene, win.view, win.host
        self.mode, self.points, self.drag, self.tall = "gez", [], None, 9.0

    # --- katmanlar
    def rows(self):
        return [(l, m.currentData(), f.currentData()) for l, m, f in self.win.rows if l in self.host.layers and m.currentData() in ("extrude", "solid") and not cloud.is_cloud(l) and not meshmodel.is_model(l)]

    def row(self, layer):
        return next((r for r in self.rows() if r[0] is layer), None)

    def _move(self, layer, back=False):
        """Koordinat dizisini katmandan sahneye (back: sahneden katmana) çevirir; Z olduğu gibi kalır."""
        a, b = layer.crs, self.scene.model.crs
        if a is None or CRS(a) == CRS(b):
            return lambda v: v
        t = Transformer.from_crs(b, a, always_xy=True) if back else Transformer.from_crs(a, b, always_xy=True)
        return lambda v: np.column_stack([*t.transform(v[:, 0], v[:, 1]), *v[:, 2:].T])

    def _to(self, layer, g, back=False):
        return shapely.transform(g, self._move(layer, back), include_z=bool(np.any(shapely.has_z(g))))

    # --- bulma ve seçim
    def find(self, p):
        """Sahnede tıklanan 3B noktadaki nesne: (katman, sıra)"""
        x, y, z = p
        reach = max(.6, self.scene.distance * .012)
        best = None
        for layer, mode, value in self.rows():
            arr, tree, _ = layer.geoms(self.scene.model.crs)
            for i in tree.query(shapely.box(x - reach, y - reach, x + reach, y + reach)):
                g = arr[i]
                d = shapely.distance(shapely.Point(x, y), shapely.force_2d(g))
                if mode == "extrude":
                    if d > reach / 2 or (d > .3 and z < float(self.scene.model.height(x, y)) + .3):
                        continue
                else:
                    c = shapely.get_coordinates(g, include_z=True)
                    if d > reach or not np.nanmin(c[:, 2]) - reach * 2 <= z <= np.nanmax(c[:, 2]) + reach * 2:
                        continue
                if best is None or d < best[0]:
                    best = d, layer, int(i)
        return best and best[1:]

    def chosen(self):
        """Seçili nesneler: (katman, gösterim, yükseklik alanı, sıralar)"""
        return [(l, m, v, np.flatnonzero(l.selected)) for l, m, v in self.rows() if l.selected.any()]

    def select(self, p, add=False):
        hit = self.find(p) if p is not None else None
        for l, _, _ in self.rows():
            if not add:
                l.selected = np.zeros(len(l.gdf), bool)
        if hit:
            l, i = hit
            l.selected = l.selected.copy()
            l.selected[i] = not l.selected[i] if add else True
        self.host.canvas.refresh()
        self.mark()
        return hit

    def mark(self, shift=(0, 0), rise=0.0):
        """Seçili nesneleri sarı çizgiyle gösterir; sürüklerken yeni yerinde."""
        c, lines, at = [], [], 0
        found = self.chosen()
        if sum(len(r) for *_, r in found) > 1000:       # çok nesnede çizgi yerine köşe noktaları
            self.scene.overlay("seçim", self._dots(found, shift, rise))
            return self.win.show_chosen()
        for layer, mode, value, rows in found:
            tall = scene3d.heights_of(layer.gdf.iloc[rows], value) if mode == "extrude" else np.zeros(len(rows))
            for g, h in zip(layer.gdf.geometry.iloc[rows], tall):
                if g is None or g.is_empty:
                    continue
                g = self._to(layer, g)
                if mode == "extrude":
                    base = self.scene.model.height(*shapely.get_coordinates(g).T)
                    levels = [None, float(np.median(base)) + max(0, np.nan_to_num(h) + rise)]
                else:
                    levels = ["z"]
                for ring in shapely.get_parts(shapely.get_rings(shapely.get_parts(g))) if g.geom_type.endswith("Polygon") else shapely.get_parts(g):
                    v = shapely.get_coordinates(ring, include_z=True)
                    v[:, :2] += shift
                    first = at
                    for level in levels:
                        q = v.copy()
                        q[:, 2] = self.scene.model.height(*q[:, :2].T) + .1 if level is None else np.nan_to_num(q[:, 2]) + rise if level == "z" else level + .05
                        c.append(q)
                        lines.append(np.arange(at, at + len(q)))
                        at += len(q)
                    if len(levels) == 2:        # düşey kenarlar
                        lines += [np.array([first + k, first + len(v) + k]) for k in range(len(v))]
        mesh = None
        if c:
            c = np.vstack(c)
            single = all(len(l) == 1 for l in lines)
            mesh = scene3d.Mesh("seçim", c, lines=None if single else lines, colors=np.tile(np.array([255, 220, 0], "uint8"), (len(c), 1)), size=9 if single else 3)
        self.scene.overlay("seçim", mesh)
        return self.win.show_chosen()

    def _dots(self, found, shift, rise):
        out = []
        for layer, mode, value, rows in found:
            v, own = shapely.get_coordinates(layer.gdf.geometry.values[rows], include_z=True, return_index=True)
            v = self._move(layer)(v)
            v[:, :2] += shift
            if mode == "extrude":
                tall = np.nan_to_num(scene3d.heights_of(layer.gdf.iloc[rows], value))[own]
                v[:, 2] = self.scene.model.height(*v[:, :2].T) + np.maximum(tall + rise, 0)
            else:
                v[:, 2] = np.nan_to_num(v[:, 2]) + rise
            out.append(v)
        v = np.vstack(out)
        return scene3d.Mesh("seçim", v, colors=np.tile(np.array([255, 220, 0], "uint8"), (len(v), 1)), size=4) if len(v) else None

    # --- değişikliği uygula
    def refresh(self, layer, text=""):
        """Katman değişti: haritayı, tabloyu ve sahnedeki yüzlerini yeniler."""
        self.host._edited(text)
        row = self.row(layer)
        if row is None:
            return self.win.rebuild()
        twin = layer.snapshot()
        twin.scene_owner = id(layer)
        ok, found = self.host._try(scene3d.layer_meshes, self.scene.model, twin, row[1], row[2])
        if ok:
            self.scene.swap(id(layer), found)
        self.mark()
        self.view.draw()

    def height_field(self, layer, value):
        """Binanın yüksekliğini tutan alan; yoksa oluşturulur ve şimdiki değerle doldurulur."""
        if isinstance(value, str):
            return value
        fields = {str(f).lower(): f for f in layer.fields}
        if FIELD in fields and core.is_number(layer.gdf[fields[FIELD]]):
            name = fields[FIELD]
        else:
            name = next(n for n in (FIELD, *(f"{FIELD}_{i}" for i in range(2, 99))) if n not in fields)
            edit.add_field(layer, name, "ondalık")
        fill = layer.gdf[name].astype("float64").fillna(float(value or 6.0))
        layer.edit(layer.gdf.assign(**{name: fill}), layer.selected)
        self.win.use_field(layer, name)
        return name

    def set_height(self, value, relative=False):
        """Seçili binaların yüksekliğini verir ya da değiştirir; diğer nesnelerin kotunu oynatır."""
        def work():
            changed = []
            for layer, mode, field, rows in self.chosen():
                if mode == "extrude":
                    field = self.height_field(layer, field)
                    unit = 3.0 if str(field).lower() in scene3d.FLOORS else 1.0
                    now = scene3d.heights_of(layer.gdf, field)
                    new = np.maximum((np.nan_to_num(now[rows]) if relative else 0) + value, .1) / unit
                    col = layer.gdf[field].astype("Float64").copy()
                    whole = layer.gdf[field].dtype.kind in "iu" or str(layer.gdf[field].dtype).startswith(("Int", "UInt"))
                    col.iloc[rows] = np.maximum(np.rint(new), 1) if whole else np.round(new, 2)
                    layer.edit(layer.gdf.assign(**{field: col.astype(layer.gdf[field].dtype)}), layer.selected)
                elif relative:
                    geo = layer.gdf.geometry.iloc[rows]
                    edit.set_geometries(layer, rows, [shapely.transform(shapely.force_3d(g), lambda v: v + [0, 0, value], include_z=True) for g in geo])
                else:
                    continue
                changed.append(layer)
            return changed
        ok, changed = self.host._try(work)
        for l in changed or []:
            self.refresh(l, "Yükseklik değişti")
        return bool(ok and changed)

    def move(self, dx, dy):
        def work():
            changed = []
            for layer, _, _, rows in self.chosen():
                geo = [shapely.transform(self._to(layer, g), lambda v: v + [dx, dy, *[0] * (v.shape[1] - 2)], include_z=bool(g.has_z)) for g in layer.gdf.geometry.iloc[rows]]
                edit.set_geometries(layer, rows, [self._to(layer, g, True) for g in geo])
                changed.append(layer)
            return changed
        ok, changed = self.host._try(work)
        for l in changed or []:
            self.refresh(l, "Nesne taşındı")

    def delete(self):
        ok, changed = self.host._try(lambda: [(edit.delete_selected(l), l)[1] for l, *_ in self.chosen()])
        for l in changed or []:
            self.refresh(l, "Seçili nesneler silindi")

    def undo(self, redo=False):
        layer = self.host.history.redo() if redo else self.host.history.undo()
        if layer is None:
            return self.win.tell("Yinelenecek değişiklik yok." if redo else "Geri alınacak değişiklik yok.")
        self.refresh(layer, "Yinelendi" if redo else "Geri alındı")
        return None

    # --- çizim
    def set_mode(self, mode):
        self.cancel()
        self.mode = mode
        self.view.setCursor(Qt.ArrowCursor if mode in ("gez", "sec") else Qt.SizeAllCursor if mode == "tasi" else Qt.SizeVerCursor if mode == "boy" else Qt.CrossCursor)
        self.win.tell(next(t for k, _, t in MODES if k == mode))

    def cancel(self):
        self.points, self.drag = [], None
        self.preview()
        self.mark()
        self.view.draw()

    def target(self, kind):
        """Çizimin gideceği katman: listede seçili olan uygunsa o, değilse sahnenin kendi çizim katmanı."""
        name = {"Polygon": "3B binalar", "LineString": "3B çizgiler", "Point": "3B noktalar"}[kind]
        shape, want = {"Polygon": ("Alan", "extrude"), "LineString": ("Çizgi", "solid"), "Point": ("Nokta", "solid")}[kind]
        now = self.host.current()
        fit = [r[0] for r in self.rows() if r[1] == want and r[0].geometry_name() == shape]
        if now in fit:
            return now
        old = next((l for l in fit if l.name == name), None)
        if old is not None:
            return old
        layer = edit.new_layer(name, kind, self.scene.model.crs, [("ad", "metin"), *([(FIELD, "ondalık")] if kind == "Polygon" else [])])
        layer.color = {"Polygon": "#d9a441", "LineString": "#c8372d", "Point": "#1f6fb2"}[kind]
        self.host.add_layers([layer])
        self.win.fill()
        self.win.use_field(layer, FIELD if kind == "Polygon" else None, want)
        return layer

    def place(self, p, square=False):
        """Çizime köşe ekler; yakın köşeye yapışır, `square` ise önceki kenara dik gider."""
        x, y, z = p
        near = edit.snap([r[0] for r in self.rows()], self.scene.model.crs, x, y, self.scene.distance * .008)
        if self.mode == "bina" and square and len(self.points) >= 2:
            a, b = np.array(self.points[-2][:2]), np.array(self.points[-1][:2])
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            v = np.array([-u[1], u[0]])
            d = np.array([x, y]) - b
            x, y = b + (v * (d @ v) if abs(d @ v) >= abs(d @ u) else u * (d @ u))
        elif near:
            x, y = near
        if self.mode == "bina":
            z = float(self.scene.model.height(x, y))
        if self.points and np.hypot(x - self.points[-1][0], y - self.points[-1][1]) < 1e-3:
            return
        self.points.append((float(x), float(y), float(z)))
        if self.mode == "nokta":
            self.finish()
        else:
            self.preview()
            self.view.draw()

    def preview(self):
        mesh = None
        if self.points:
            p = np.array(self.points)
            p[:, 2] += .15
            if self.mode == "bina" and len(p) > 2:
                top = p + [0, 0, 0]
                top[:, 2] = np.median(p[:, 2]) + self.tall
                n = len(p)
                lines = [np.r_[np.arange(n), 0], np.r_[np.arange(n), 0] + n, *[np.array([i, i + n]) for i in range(n)]]
                p = np.vstack([p, top])
            else:
                lines = [np.arange(len(p))] if len(p) > 1 else None
            mesh = scene3d.Mesh("çizim", p, lines=lines, colors=np.tile(np.array([255, 60, 40], "uint8"), (len(p), 1)), size=8 if lines is None else 3)
        self.scene.overlay("çizim", mesh)

    def finish(self):
        if not self.points:
            return
        kind = {"bina": "Polygon", "cizgi": "LineString", "nokta": "Point"}.get(self.mode)
        if kind is None:
            return

        def work():
            pts = [q[:2] for q in self.points] if kind == "Polygon" else self.points
            g = edit.make_geometry(kind, pts)
            layer = self.target(kind)
            values = {}
            if kind == "Polygon":
                field = self.height_field(layer, self.row(layer)[2])
                values[field] = round(self.tall / 3) if str(field).lower() in scene3d.FLOORS else round(self.tall, 2)
            edit.add_features(layer, [self._to(layer, g, True)], values=values)
            return layer
        ok, layer = self.host._try(work)
        if ok:
            self.points = []
            self.preview()
            self.refresh(layer, "Çizim eklendi")

    # --- fare ve klavye: True dönerse görünüm olayı kendisi işlemez
    def press(self, x, y, keys):
        if self.mode not in ("tasi", "boy"):
            return False
        p = self.view.at(x, y)
        if p is None:
            return False
        hit = self.find(p)
        if hit is None:
            return False
        if not hit[0].selected[hit[1]]:
            self.select(p, bool(keys & Qt.ControlModifier))
        self.drag = {"from": p, "y": y, "shift": (0.0, 0.0), "rise": 0.0}
        return True

    def pull(self, x, y):
        if self.drag is None:
            return False
        d, s = self.drag, self.scene
        w, h = self.view.width(), self.view.height()
        if self.mode == "boy":
            eye = np.array(s.renderer.GetActiveCamera().GetPosition())
            far = np.linalg.norm((np.array(d["from"]) - s.model.origin) * [1, 1, s.scale] - eye)
            d["rise"] = float((d["y"] - y) / h * 2 * far * np.tan(np.radians(15)) / max(np.cos(np.radians(s.tilt)), .25) / s.scale)
        else:       # tutulan noktanın kotundaki yatay düzlemde
            eye, way = s.ray_at(x, y, w, h)
            if way[2] > -1e-6:
                return True
            t = (d["from"][2] - eye[2]) / way[2]
            d["shift"] = float(eye[0] + way[0] * t - d["from"][0]), float(eye[1] + way[1] * t - d["from"][1])
        self.mark(d["shift"], d["rise"])
        self.win.tell(f"Yükseklik değişimi {core.fmt(d['rise'], 2)} m" if self.mode == "boy" else f"Taşıma {core.fmt(np.hypot(*d['shift']), 2)} m")
        self.view.draw(quick=True)
        return True

    def release(self):
        d, self.drag = self.drag, None
        if d is None:
            return False
        if abs(d["rise"]) > .01:
            self.set_height(d["rise"], relative=True)
        elif np.hypot(*d["shift"]) > .01:
            self.move(*d["shift"])
        else:
            self.mark()
            self.view.draw()
        return True

    def click(self, p, keys):
        if self.mode == "gez" or (p is None and self.mode != "sec"):
            return self.win.show_point(p)
        if self.mode in ("bina", "cizgi", "nokta"):
            return self.place(p, bool(keys & Qt.ShiftModifier))
        self.select(p, bool(keys & Qt.ControlModifier))
        self.view.draw()
        return None

    def key(self, e):
        k, ctrl = e.key(), bool(e.modifiers() & Qt.ControlModifier)
        if ctrl and k in (Qt.Key_Z, Qt.Key_Y):
            self.undo(redo=k == Qt.Key_Y)
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self.points:
            self.finish()
        elif k == Qt.Key_Backspace and self.points:
            self.points.pop()
            self.preview()
            self.view.draw()
        elif k == Qt.Key_Escape:
            self.cancel()
        elif k == Qt.Key_Delete and self.chosen():
            self.delete()
        else:
            return False
        return True


def describe(layer, row, limit=12):
    """Seçilen nesnenin öznitelikleri, okunur biçimde."""
    r = layer.gdf.iloc[row]
    rows = [(f, r[f]) for f in layer.fields][:limit]
    return "\n".join([f"{layer.name}", *(f"{k}: {core.fmt(v, 2) if isinstance(v, (float, np.floating)) else '' if v is None else v}" for k, v in rows)])

