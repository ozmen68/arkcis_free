"""Bina içi: plandan oda çıkarma ve katlar arası yol bulma."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .core import PaftaError
from .network import work_crs


def rooms(gdf, door=1.2, least=1.0, names=None, name_field=None, floor=None):
    """Duvar çizgilerinden odalar. Kapı boşlukları `door` metreye kadar kapatılır."""
    work = work_crs(gdf)
    data = gdf[gdf.geometry.notna()]
    geo = shapely.force_2d(data.geometry.to_crs(work).to_numpy())
    geo = np.array([g.boundary if g.geom_type.endswith("Polygon") else g for g in geo], dtype=object)
    if not np.isin(shapely.get_type_id(geo), (1, 2, 5)).all():
        raise PaftaError("Duvarlar çizgi ya da alan olmalı.")
    groups = data[floor].astype(str).to_numpy() if floor else np.array([""] * len(data))
    rows = []
    for level in dict.fromkeys(groups):
        walls = shapely.get_parts(shapely.union_all(geo[groups == level]))
        if door > 0:
            walls = shapely.get_parts(shapely.union_all(np.concatenate([walls, _doors(walls, door)])))
        rows += [(level, g) for g in shapely.get_parts(shapely.polygonize(walls)) if g.area >= least]
    if not rows:
        raise PaftaError("Kapalı oda bulunamadı. Kapı genişliğini artırmayı dene.")
    out = gpd.GeoDataFrame({"no": range(1, len(rows) + 1), "alan_m2": [round(g.area, 2) for _, g in rows]}, geometry=gpd.GeoSeries([g for _, g in rows], crs=work))
    if floor:
        out.insert(1, floor, [r[0] for r in rows])
    if names is not None and name_field:
        pts = names.geometry.to_crs(work).to_numpy()
        same = names[floor].astype(str).to_numpy() if floor and floor in names else None
        text = [None] * len(out)
        for p, r in zip(*shapely.STRtree(out.geometry.to_numpy()).query(pts, predicate="intersects")):
            if text[r] is None and (same is None or same[p] == rows[r][0]):
                text[r] = str(names[name_field].iloc[p])
        out.insert(1, "ad", text)
    return out.to_crs(gdf.crs)


def _doors(walls, door):
    """Boşta kalan duvar uçlarını, uzantısındaki ya da yakındaki duvara bağlar."""
    ends = np.array([shapely.get_coordinates(w)[[0, -1]] for w in walls]).reshape(-1, 2)
    before = np.array([shapely.get_coordinates(w)[[1, -2]] for w in walls]).reshape(-1, 2)
    owner = np.repeat(np.arange(len(walls)), 2)
    _, code, count = np.unique(ends.round(3), axis=0, return_inverse=True, return_counts=True)
    loose = np.nonzero(count[code.ravel()] == 1)[0]
    tree, out = shapely.STRtree(walls), []
    for i in loose:
        p, way = ends[i], ends[i] - before[i]
        way = way / (np.hypot(*way) or 1)
        ray = shapely.linestrings([p + way * 1e-6, p + way * door])
        hits = [k for k in tree.query(ray, predicate="intersects") if k != owner[i]]
        if hits:        # önce duvarın kendi doğrultusu
            found = shapely.get_coordinates(shapely.intersection(ray, shapely.union_all(walls[hits])))
            q = found[np.argmin(np.hypot(*(found - p).T))]
        else:
            near = [j for j in loose if owner[j] != owner[i] and np.hypot(*(ends[j] - p)) <= door]
            if not near:
                continue
            q = ends[min(near, key=lambda j: np.hypot(*(ends[j] - p)))]
        out.append(shapely.linestrings([p, q]))
    return np.array(out, dtype=object)


def level(value):
    if value is None or value is pd.NA or value != value:
        return None
    return str(int(value)) if isinstance(value, (float, np.floating)) and float(value).is_integer() else str(value).strip()


def route(ways, floor, links, start, end, seconds, stops, sfloor, names, speed=1.2, snap=20.0, usable=None):
    """Durakları verilen sırada birleştirir. links: asansör ve merdiven noktaları; start ve end, bağladığı katların alanları."""
    if speed <= 0:
        raise PaftaError("Yürüme hızı sıfırdan büyük olmalı.")
    work = work_crs(ways)
    lines = shapely.force_2d(ways.geometry.to_crs(work).to_numpy())
    floors = np.array([level(v) for v in ways[floor]], dtype=object)
    calls = []          # (kat, nokta, açıklama)
    for g, f, n in zip(stops.geometry.to_crs(work), stops[sfloor], names):
        calls.append((level(f), g, f"“{n}” durağı"))
    if len(calls) < 2:
        raise PaftaError("En az iki durak gerekir.")
    joins = []
    if links is not None:
        cost = pd.to_numeric(links[seconds], errors="coerce").fillna(15.0).to_numpy(float) if seconds else np.full(len(links), 15.0)
        kind = links[usable].astype(str).tolist() if usable else ["bağlantı"] * len(links)
        for g, a, b, c, k in zip(links.geometry.to_crs(work), links[start], links[end], cost, kind):
            a, b = level(a), level(b)
            if a is None or b is None or a == b:
                continue
            joins.append((len(calls), len(calls) + 1, max(c, .01), k))
            calls += [(a, g, f"{a} katındaki {k}"), (b, g, f"{b} katındaki {k}")]
    nodes, edges, spot = {}, [], [None] * len(calls)

    def node(f, xy):
        return nodes.setdefault((f, round(float(xy[0]), 3), round(float(xy[1]), 3)), len(nodes))
    for f in dict.fromkeys(floors):
        use = [g for g, k in zip(lines, floors) if k == f and g is not None and not g.is_empty]
        if f is None or not use:
            continue
        parts = shapely.get_parts(shapely.line_merge(shapely.union_all(use)))
        here = [i for i, c in enumerate(calls) if c[0] == f]
        cuts = {}
        if here:
            pts = np.array([calls[i][1] for i in here], dtype=object)
            idx, dist = shapely.STRtree(parts).query_nearest(pts, return_distance=True, all_matches=False)
            for p, k, d in zip(*idx, dist):
                if d <= snap:
                    cuts.setdefault(k, []).append((float(shapely.line_locate_point(parts[k], pts[p])), here[p]))
        for k, line in enumerate(parts):
            c = shapely.get_coordinates(line)
            own = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
            stopsat = sorted({0.0, own[-1], *(d for d, _ in cuts.get(k, []))})
            seen = {}
            for a, b in zip(stopsat[:-1], stopsat[1:]):
                piece = shapely.ops.substring(line, a, b)
                q = shapely.get_coordinates(piece)
                seen[a], seen[b] = node(f, q[0]), node(f, q[-1])
                edges.append((seen[a], seen[b], (b - a) / speed, f, piece, None))
            for d, i in cuts.get(k, []):
                spot[i] = seen[d]
    for i, (f, _, what) in enumerate(calls[:len(stops)]):
        if spot[i] is None:
            raise PaftaError(f"{what} için {f} katında {snap:g} m içinde koridor yok.")
    for a, b, c, k in joins:
        if spot[a] is not None and spot[b] is not None:
            edges.append((spot[a], spot[b], c, None, None, k))
    n = len(nodes)
    best = {}
    for i, e in enumerate(edges):
        for a, b in ((e[0], e[1]), (e[1], e[0])):
            if a != b and ((a, b) not in best or edges[best[a, b]][2] > e[2]):
                best[a, b] = i
    keys = np.array(list(best))
    graph = coo_matrix(([max(edges[i][2], 1e-9) for i in best.values()], keys.T), (n, n)).tocsr()
    rows, geo, guide, total = [], [], [], 0.0
    for s in range(len(stops) - 1):
        dist, prev = dijkstra(graph, indices=spot[s], return_predecessors=True)
        if not np.isfinite(dist[spot[s + 1]]):
            raise PaftaError(f"{calls[s][2]} ile {calls[s + 1][2]} arasında yol yok. Katları bağlayan merdiven ya da asansör noktalarını denetle.")
        path = [spot[s + 1]]
        while path[-1] != spot[s]:
            path.append(int(prev[path[-1]]))
        path = path[::-1]
        run, now = [], calls[s][0]

        def flush():
            if run:
                g = shapely.line_merge(shapely.multilinestrings(run))
                rows.append((len(rows) + 1, now, names[s], names[s + 1], round(g.length, 1), round(g.length / speed, 1)))
                geo.append(g)
                guide.append((len(guide) + 1, f"{now} katında {g.length:.0f} m yürü", round(g.length / speed, 1)))
                run.clear()
        for a, b in zip(path[:-1], path[1:]):
            e = edges[best[a, b]]
            if e[4] is None:
                flush()
                to = next(k[0] for k, v in nodes.items() if v == b)
                guide.append((len(guide) + 1, f"{e[5].capitalize()} ile {to} katına geç", round(e[2], 1)))
                now = to
            else:
                run.append(shapely.get_coordinates(e[4]))
        flush()
        guide.append((len(guide) + 1, f"{names[s + 1]} noktasına vardın", 0.0))
        total += float(dist[spot[s + 1]])
    legs = gpd.GeoDataFrame(rows, columns=["sıra", "kat", "nereden", "nereye", "uzunluk_m", "süre_sn"], geometry=gpd.GeoSeries(geo, crs=work)).to_crs(ways.crs)
    return legs, pd.DataFrame(guide, columns=["sıra", "adım", "süre_sn"]), total
