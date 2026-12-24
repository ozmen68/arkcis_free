"""ArcGIS çok yüzlü (multipatch) nesneleri. TIN ve çok yüzlü yüzey kodları, bellekteki dizilişi aynı olan alan kodlarına çevrilir."""
import struct

import numpy as np
import pyogrio
import shapely

# WKB türü: Triangle -> Polygon, TIN ve PolyhedralSurface -> MultiPolygon
SAME = {17: 3, 16: 6, 15: 6}


def plain(wkb):
    """GEOS'un okuyabildiği WKB."""
    b = bytearray(wkb)

    def walk(at):
        e = "<" if b[at] == 1 else ">"
        raw, = struct.unpack_from(e + "I", b, at + 1)
        old_z = bool(raw & 0x80000000)
        kind = raw & 0x0FFFFFFF
        base, dims = kind % 1000, kind // 1000      # 1: Z, 2: M, 3: ZM
        size = 2 + (dims in (1, 3) or old_z) + (dims in (2, 3) or bool(raw & 0x40000000))
        struct.pack_into(e + "I", b, at + 1, raw - base + SAME.get(base, base))
        at += 5
        if base == 1:
            return at + 8 * size
        n, = struct.unpack_from(e + "I", b, at)
        at += 4
        if base == 2:
            return at + 8 * size * n
        for _ in range(n):
            if base in (3, 17):
                m, = struct.unpack_from(e + "I", b, at)
                at += 4 + 8 * size * m
            else:
                at = walk(at)
        return at
    walk(0)
    return bytes(b)


def geometry(wkb):
    """Tek bir çok parçalı alan; alan dışı parçası olan karışık toplulukları olduğu gibi bırakır."""
    if wkb is None:
        return None
    g = shapely.from_wkb(plain(wkb))
    parts = shapely.get_parts(shapely.get_parts(g)) if g.geom_type == "GeometryCollection" else [g]
    return shapely.multipolygons(list(parts)) if g.geom_type == "GeometryCollection" and len(parts) and all(
        p.geom_type == "Polygon" for p in parts) else g


def read(source, **opts):
    """`pyogrio.read_dataframe` karşılığı."""
    import geopandas as gpd
    data = pyogrio.read_dataframe(source, read_geometry=False, **opts)
    meta, _, raw, _ = pyogrio.raw.read(source, columns=[], **{k: v for k, v in opts.items() if k != "fid_as_index"})
    geo = np.array([geometry(w) for w in raw], dtype=object)
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries(geo, index=data.index, crs=meta["crs"]), crs=meta["crs"])
