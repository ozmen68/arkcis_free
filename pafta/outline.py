"""Tıklanan ya da kutuyla gösterilen nesnenin sınırını görüntüden çıkarma (SAM 2.1)."""
import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from rasterio import features

from . import deep, zoo
from .core import PaftaError
from .imagery import _crs
from .raster import _open

SIDE = 1024                # modelin gördüğü görüntünün kenarı (piksel)
MASK = 256                 # maskenin kenarı
SIZES = ("kendiliğinden", "küçük", "orta", "büyük")
_net = {}


def _model():
    first = str(zoo.path("sinir"))
    if _net.get("path") != first:
        _net.update(look=deep.Model(first).net, draw=deep.Model(zoo.folder("sinir") / "decoder.onnx").net, path=first)
    return _net


class View:
    """Görüntünün bir penceresi; bir kez kodlanır, sonra her tıklama anında yanıtlanır."""

    def __init__(self, layer, x, y, side, bands=None):
        """x, y: pencerenin ortası; side: kenarı (ikisi de görüntünün koordinat sisteminde)."""
        with _open(layer) as src:
            self.crs = _crs(src)
            own = deep.cell_metres(src)
            cell = max(own, side * deep._metres(src) / SIDE)
            count = src.count - (src.count > 1 and src.colorinterp[-1].name == "alpha")
            bands = bands or ([1, 2, 3] if count >= 3 else [1])
            with deep.Grid(src, cell, bands) as g:
                g.to_byte()
                col, row = ~g.transform @ (x, y)
                c, r = int(col) - SIDE // 2, int(row) - SIDE // 2
                data, self.ok = g.read(c, r, SIDE, SIDE)
                self.t = g.transform @ g.transform.translation(c, r)
        if not self.ok.any():
            raise PaftaError("Burada görüntü yok.")
        if len(data) != 3:
            data = np.repeat(data[:1], 3, 0)
        x_ = (data / 255 - np.array([.485, .456, .406], "float32")[:, None, None]) / np.array([.229, .224, .225], "float32")[:, None, None]
        net = _model()["look"]
        self.seen = dict(zip([o.name for o in net.get_outputs()], net.run(None, {"image": x_[None].astype("float32")})))

    def pixel(self, x, y):
        return ~self.t @ (x, y)

    def fits(self, x, y, side):
        """Nokta pencerenin içinde ve yakınlık benzer mi?"""
        c, r = self.pixel(x, y)
        return SIDE * .08 < c < SIDE * .92 and SIDE * .08 < r < SIDE * .92 and .5 < side / (abs(self.t.a) * SIDE) < 1.6

    def outline(self, points=(), box=None, size=SIZES[0]):
        """points: (x, y, dahil mi); box: (x0, y0, x1, y1). -> (sınır ya da None, güven 0-1)"""
        at, kind = [], []
        if box is not None:
            a, b = self.pixel(box[0], box[3]), self.pixel(box[2], box[1])
            at += [a, b]
            kind += [2, 3]
        for x, y, on in points:
            at.append(self.pixel(x, y))
            kind.append(1 if on else 0)
        if not at:
            return None, 0.0
        masks, score = _model()["draw"].run(None, {
            **{k: self.seen[k] for k in ("image_embed", "high_res_feats_0", "high_res_feats_1")}, "point_coords": np.array([at], "float32"),
            "point_labels": np.array([kind], "float32"), "mask_input": np.zeros((1, 1, MASK, MASK), "float32"), "has_mask_input": np.zeros(1, "float32")})
        masks, score = masks[0], score[0]
        if size == SIZES[0]:
            k = int(score.argmax())
        else:
            k = int(np.argsort((masks > 0).sum((1, 2)), kind="stable")[SIZES.index(size) - 1])
        return self._shape(masks[k], [p for p, q in zip(at, kind) if q == 1], [p for p, q in zip(at, kind) if q == 0]), float(np.clip(score[k], 0, 1))

    def parts(self, points, least=0.0, most=1e30, sure=.7):
        """Noktaların içinde olabileceği parçalar, nesneler ve bütünler; aynı sınır bir kez. least, most: alan aralığı."""
        px = abs(self.t.a * self.t.e - self.t.b * self.t.d) * (SIDE / MASK)**2
        kept = []
        for x, y in points:
            at = self.pixel(x, y)
            if not (0 <= at[0] < SIDE and 0 <= at[1] < SIDE):
                continue
            masks, score = _model()["draw"].run(None, {
                **{k: self.seen[k] for k in ("image_embed", "high_res_feats_0", "high_res_feats_1")}, "point_coords": np.array([[at]], "float32"),
                "point_labels": np.ones((1, 1), "float32"), "mask_input": np.zeros((1, 1, MASK, MASK), "float32"), "has_mask_input": np.zeros(1, "float32")})
            for m, s in zip(masks[0], score[0]):
                on = m > 0
                n = int(on.sum())
                if s < sure or not least < n * px < most or any((on & o).sum() > .8 * (on | o).sum() for o, *_ in kept):
                    continue
                kept.append((on, m, at))
        got = [self._shape(m, [at], []) for _, m, at in kept]
        return [g for g in got if g is not None]

    def _shape(self, mask, inside, outside):
        m = (cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR) > 0) & self.ok
        n, lab, stat, _ = cv2.connectedComponentsWithStats(m.astype("uint8"), connectivity=4)
        if n < 2:
            return None
        hit = {int(lab[int(np.clip(r, 0, SIDE - 1)), int(np.clip(c, 0, SIDE - 1))]) for c, r in inside} - {0}
        keep = hit or {1 + int(stat[1:, cv2.CC_STAT_AREA].argmax())}
        m = np.isin(lab, list(keep))
        geoms = [shapely.geometry.shape(g) for g, _ in features.shapes(m.astype("uint8"), m, 4)]
        least = max(12.0, m.sum() * .002)      # küçük delikler gürültüdür; dışarıda bırakılan noktanın deliği kalır
        dots = [shapely.Point(p) for p in outside]
        parts = []
        for g in geoms:
            holes = [h for h in g.interiors if shapely.Polygon(h).area > least or any(shapely.Polygon(h).contains(d) for d in dots)]
            parts.append(shapely.make_valid(shapely.simplify(shapely.Polygon(g.exterior, holes), 1.2)))
        geom = shapely.union_all(parts)
        if geom.geom_type == "GeometryCollection":
            geom = shapely.union_all([p for p in geom.geoms if p.area > 0])
        t = self.t
        return shapely.transform(geom, lambda v: np.column_stack([t.a * v[:, 0] + t.b * v[:, 1] + t.c, t.d * v[:, 0] + t.e * v[:, 1] + t.f])) if geom.area > 0 else None


def refine(layer, marks, width=0.0, bands=None, report=lambda t: None):
    """Kutu, kaba alan ya da nokta katmanını görüntüdeki gerçek sınırlara çevirir; öznitelikler korunur."""
    with _open(layer) as src:
        crs, metres, own = _crs(src), deep._metres(src), deep.cell_metres(src)
        edge = shapely.box(*src.bounds)
    gdf = marks.gdf[marks.gdf.geometry.notna() & ~marks.gdf.geometry.is_empty]
    if not len(gdf):
        raise PaftaError("Nesne katmanı boş.")
    if crs is not None and gdf.crs is not None:
        gdf = gdf.to_crs(crs)
    geoms = gdf.geometry.values
    dot = shapely.get_type_id(geoms) == 0
    if not (dot | np.isin(shapely.get_type_id(geoms), (3, 6))).all():
        raise PaftaError("Katman nokta ya da alan olmalı.")
    b = shapely.bounds(geoms)
    size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    usual = float(np.median(size[~dot])) if (~dot).any() else width / metres or own * SIDE / 6 / metres
    size[dot] = width / metres or usual
    # orta boy nesne görüntüde yaklaşık 130 piksel olsun; çok büyük nesne kendi penceresini alır
    side = max(own * SIDE / metres, usual * 8)
    mid = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])
    inside = shapely.intersects(shapely.points(mid), edge)
    groups = {}
    for i in np.flatnonzero(inside):
        if size[i] > side * .45:
            groups[("tek", i)] = [i]
        else:
            groups.setdefault(tuple(np.round(mid[i] / (side / 2)).astype(int)), []).append(i)
    out, sure = np.array([None] * len(gdf), object), np.zeros(len(gdf))
    for n, (key, rows) in enumerate(groups.items(), 1):
        report(f"Sınırlar çıkarılıyor: {n}/{len(groups)} bölge")
        if key[0] == "tek":
            centre, wide = mid[rows[0]], size[rows[0]] * 1.6
        else:
            centre, wide = np.array(key) * side / 2, side
        try:
            view = View(layer, *centre, wide, bands)
        except PaftaError:
            continue
        for i in rows:
            geom, score = view.outline([(*mid[i], True)] if dot[i] else [], None if dot[i] else b[i])
            if geom is not None and not dot[i]:     # sınır kutudan taşmaz
                pad = size[i] * .15
                geom = shapely.intersection(geom, shapely.box(b[i, 0] - pad, b[i, 1] - pad, b[i, 2] + pad, b[i, 3] + pad))
                geom = shapely.union_all([p for p in shapely.get_parts(geom) if p.area > 0]) if geom.area > 0 else None
            out[i], sure[i] = geom, score
    done = np.array([g is not None for g in out])
    if not done.any():
        raise PaftaError("Hiçbir nesnenin sınırı çıkarılamadı. Katmanla görüntünün aynı yerde olduğunu denetle.")
    res = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))[done].reset_index(drop=True)
    res["sınır_güveni"] = np.round(100 * sure[done], 1)
    res["sınır_alan_m2"] = np.round(shapely.area(out[done]) * metres**2, 2)
    return gpd.GeoDataFrame(res, geometry=list(out[done]), crs=crs or gdf.crs), int((~done).sum())
