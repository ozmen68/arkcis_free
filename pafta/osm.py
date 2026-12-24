"""OpenStreetMap dosyaları (.osm, .pbf): rota için hazır yol katmanı ve adres eşleme için adres noktaları."""
import geopandas as gpd
import pandas as pd
import pyogrio

ROADS, ADDRESSES = "Yollar (rota için)", "Adresler"
EXT = {".osm", ".pbf"}
# Hız sınırı yazılmamış yollar için varsayılanlar (km/sa)
SPEED = {"motorway": 120, "trunk": 90, "primary": 70, "secondary": 60, "tertiary": 50, "unclassified": 40, "residential": 30,
         "living_street": 20, "service": 20, "road": 30, "motorway_link": 60, "trunk_link": 50, "primary_link": 50, "secondary_link": 40,
         "tertiary_link": 40}


def tag(data, key):
    if key in data:
        return data[key].astype("string")
    text = data["other_tags"].astype("string") if "other_tags" in data else pd.Series(pd.NA, data.index, dtype="string")
    return text.str.extract(rf'(?:^|,)"{key}"=>"((?:[^"\\]|\\.)*)"', expand=False).str.replace('\\"', '"', regex=False)


def roads(path, most=None):
    kinds = ", ".join(f"'{k}'" for k in SPEED)
    d = pyogrio.read_dataframe(path, layer="lines", where=f"highway IN ({kinds})", max_features=most)
    limit = tag(d, "maxspeed").str.extract(r"^\s*(\d+)\s*(mph)?")
    speed = pd.to_numeric(limit[0]) * limit[1].notna().map({True: 1.609344, False: 1.0})
    speed = speed.where(speed > 0).fillna(d["highway"].map(SPEED).astype("Float64")).astype("float64").round()
    way = tag(d, "oneway").str.lower()
    turning = tag(d, "junction").isin(["roundabout", "circular"]) | (d["highway"] == "motorway")
    way = way.mask(way.isna() & turning, "yes")     # döner kavşak ve otoyol yazılmasa da tek yönlüdür
    way = way.map({"yes": "F", "true": "F", "1": "F", "-1": "T", "reverse": "T"}).fillna("B")
    return gpd.GeoDataFrame({"osm_id": d["osm_id"], "ad": d["name"].astype("string").fillna(tag(d, "ref")), "tür": d["highway"], "hız": speed,
                             "yön": way, "erişim": tag(d, "access"), "köprü": tag(d, "bridge")}, geometry=d.geometry.values, crs=d.crs)


def addresses(path, most=None):
    parts = []
    for layer in ("points", "multipolygons"):
        try:
            d = pyogrio.read_dataframe(path, layer=layer, where="other_tags LIKE '%\"addr:%'", max_features=most)
        except pyogrio.errors.DataLayerError:
            continue
        geo = d.geometry if layer == "points" else d.geometry.representative_point()
        out = {"yol": tag(d, "addr:street").fillna(tag(d, "addr:place")), "no": tag(d, "addr:housenumber"),
               "mahalle": tag(d, "addr:neighbourhood").fillna(tag(d, "addr:suburb")).fillna(tag(d, "addr:quarter")),
               "ilçe": tag(d, "addr:district"), "il": tag(d, "addr:province").fillna(tag(d, "addr:city")), "ad": d["name"].astype("string")}
        parts.append(gpd.GeoDataFrame(out, geometry=geo.values, crs=d.crs))
    out = pd.concat(parts, ignore_index=True)
    return out[out["yol"].notna()].reset_index(drop=True)


READ = {ROADS: roads, ADDRESSES: addresses}
