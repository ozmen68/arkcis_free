"""Pafta.exe --betik ornek_betik.py ile pencere açmadan çalışan örnek."""
import csv
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

klasor = Path(tempfile.mkdtemp())
veri = gpd.GeoDataFrame({"ad": ["Işık", "Çam"]}, geometry=[box(500000, 4400000, 500100, 4400100),
                                                          box(500200, 4400000, 500300, 4400100)], crs=5254)
katman = pafta.ekle(veri, "Parseller")  # noqa: F821 - pafta nesnesini uygulama verir
tampon = pafta.calistir("buffer", a=katman, metres=25)  # noqa: F821
pafta.kaydet(tampon, klasor / "tampon.gpkg")  # noqa: F821
geri = pafta.ac(klasor / "tampon.gpkg")  # noqa: F821
with open(klasor / "ozet.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["ad", "alan"], *zip(geri.gdf["ad"], geri.gdf.area.round(1))])
print("Bitti:", len(geri.gdf), "kayıt,", klasor)
