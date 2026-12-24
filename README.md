# Pafta

Windows için bağımsız, Türkçe masaüstü CBS uygulaması. ArcGIS Pro gerektirmez. "Pafta" geçici addır.

Pafta, Esri ile bağlantılı değildir. Esri kodu, simgesi ya da ekran tasarımı içermez.

## Sürüm 0.1

- **Veri:** `.gdb`, Shapefile, GeoPackage, GeoJSON, KML, DXF, GML, CSV ve GeoTIFF açar. `.gdb`, Shapefile, GeoPackage, GeoJSON ve CSV olarak kaydeder.
- **Harita:** gezinme, ölçek, koordinat dönüşümü, renklendirme, etiket, uzunluk ve alan ölçümü.
- **Tablo:** sıralama, seçim, hücre düzenleme, özniteliğe ve konuma göre seçim.
- **Analiz:** tampon, kes, kesişim, birleşim, fark, kaynaştır, konuma göre birleştir ve diğerleri (11 araç).
- **Çıktı:** başlık, lejant, kuzey oku ve ölçekle PDF ya da PNG.

Düzenlemeler kaynak dosyaya yazılmaz. Projeyle birlikte `<proje>_veri.gpkg` dosyasında saklanır; "Dışa aktar" ile yeni dosyaya yazılır.

Sonraki adımlar: [docs/PLAN.md](docs/PLAN.md)

## Çalıştırma

Hazır Windows paketi: **Actions > Windows > son başarılı çalışma > Pafta-Windows**. Zip dosyasını aç ve `Pafta.exe` dosyasını çalıştır.

Kaynaktan (Python 3.13):

```
pip install -r requirements.txt
python -m pafta
```

Testler: `pip install pytest`, ardından `python -m pytest`.

## Kod düzeni

- `pafta/core.py`: veri, analiz, proje dosyası (arayüzden bağımsız)
- `pafta/render.py`: harita ve sayfa çizimi
- `pafta/widgets.py`: tuval, tablo, pencereler
- `pafta/window.py`: ana pencere ve araç listesi
