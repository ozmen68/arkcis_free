# Pafta

Windows için bağımsız, Türkçe masaüstü CBS uygulaması. ArcGIS Pro gerektirmez. "Pafta" geçici addır.

Pafta, Esri ile bağlantılı değildir. Esri kodu, simgesi ya da ekran tasarımı içermez.

## Sürüm 0.27

- **Kullanım kılavuzu (F1):** 120'den çok konunun adım adım Türkçe anlatımı ve her aracın açıklama sayfası. Yapmak istediğini kendi sözlerinle yazınca ilgili anlatım çıkar; arama internetsiz çalışır ve yapay zekâ kullanmaz. Anlatımdaki menü adına tıklayınca komut açılır. Kılavuz PDF olarak kaydedilebilir.
- **Veri:** `.gdb`, Shapefile, GeoPackage, GeoJSON, KML, DXF, GML, CSV, OpenStreetMap (.osm, .pbf), LiDAR (.las, .laz), deniz haritası (S-57 .000), DGN, BAG, DTED ve GeoTIFF açar. `.gdb`, Shapefile, GeoPackage, GeoJSON ve CSV, Excel, ODS, KML, GML, DXF, FlatGeobuf, GPX ve MapInfo olarak kaydeder.
- **3B kent ve yapı modelleri:** CityGML, CityJSON, IFC, 3D Tiles (`tileset.json`) ve `.glb` açma; binaları CityJSON olarak yazma; konumu yazılmamış IFC modelini yerine oturtma.
- **Büyük nokta bulutu:** bilgisayardaki ya da internetteki COPC dosyasından yalnızca çalışma alanını alma.
- **Saha:** telefonla form doldurarak konumlu ve fotoğraflı kayıt toplama (aynı kablosuz ağda, uygulama kurmadan; bağlantı yokken kayıtlar telefonda bekler). Konumlu fotoğrafları haritaya koyma, bakış yönü, 360° görüntüleyici.
- **Harita:** bir projede birden çok harita, gezinme, ölçek, koordinat dönüşümü, uzunluk ve alan ölçümü. Çizim arka planda yapılır; çok büyük görüntülerin yalnızca ekrandaki kısmı okunur.
- **Sembol ve etiket:** kategori, dereceli renk ve boyut (doğal kırılma, eşit adet, eşit aralık, standart sapma), renk rampaları, tarama, çizgi ve nokta biçimleri, ifadeyle etiket, ölçeğe göre görünürlük.
- **Özel gösterimler:** ısı haritası, pasta ve çubuk grafik, nokta yoğunluğu, iki değişkenli renk ve koşullara göre sembol (Katman > Görünüm).
- **Arama ve gezinme:** üstteki kutudan yer adı, koordinat (derece, UTM, harita metresi, harita bağlantısı) ya da katmandaki kayıt arama; yer imleri; katman süzgeci.
- **Kurtarma:** açık çalışma üç dakikada bir yedeklenir; program beklenmedik biçimde kapanırsa açılışta geri getirilir.
- **Çevrimiçi:** OpenStreetMap, XYZ, WMS, WMTS ve WFS katmanları. Ekrandaki alanın OpenStreetMap verisini (yol, bina, iş yeri, su, arazi kullanımı, toplu taşıma, sınır, adres ya da kendi etiketin) düzenlenebilir katman olarak indirme.
- **İnternetsiz altlık:** haritayı karo paketine (MBTiles) çevirme; MBTiles ve PMTiles paketlerini açma.
- **İklim ve hava verisi:** NetCDF ve GRIB açma, zaman çubuğuyla oynatma, ay, mevsim ve yıl özetleri, uzun yıllardan fark, yerlerin zaman serisi grafiği.
- **Sayfa düzeni:** sürükleyerek düzenlenen sayfalar; harita, lejant, tablo, ölçek, metin ve resim öğeleri; seri pafta.
- **Tablo:** sıralama, seçim, hücre düzenleme, özniteliğe ve konuma göre seçim.
- **Çizim ve düzenleme:** yeni katman, nokta/çizgi/alan çizimi, köşe düzenleme, taşıma, bölme, birleştirme, silme, yakalama, geri al ve yinele.
- **Alanlar:** alan ekleme ve silme, ifadeyle alan hesaplama, ortak alanla tablo birleştirme.
- **Sayıyla çizim:** çizerken koordinat, kenar ve semt, dönüş açısı, dik ayak ve dik boy yazarak köşe girme; üç noktadan yay; paralel çizgi.
- **Ölçme ve imar:** NCN ve metin nokta listeleri, koordinat özet çizelgesi, ortak noktalarla dönüşüm ve uyuşumsuz nokta testi, ölçülendirme, röper ölçüleri, alana göre ifraz, tevhid, 18. madde için ortaklık payı, dağıtım ve cetveller, aplikasyon ve röperli kroki sayfaları.
- **Arazi ve afet:** su baskını (düzeyi kaydırarak izleme, alan, hacim, etkilenen nesneler, animasyon), dere taşkını (HAND), yer şekilleri, ıslaklık ve LS indeksleri, engebelilik, sırt çizgileri, alt havzalar, toprak kaybı (RUSLE), heyelan duyarlılığı.
- **Elle düzeltme:** yükseklik modelinde çizilen alanı doldurma, düzleme, yükseltme, yumuşatma; nokta bulutunda kesitten ya da haritadan seçilen noktaların sınıfını değiştirme ve silme.
- **PostGIS:** tablo açma ve yükleme, çok kullanıcılı düzenleme, çakışma çözme, sürüm oluşturma ve ana tabloya aktarma. Parola diske yazılmaz.
- **Veri kuralları:** değer listeleri, ilişkiler ve 12 topoloji kuralı; geçersiz geometri, yineleme, örtüşme ve boşlukları kendiliğinden düzeltme.
- **Analiz:** tampon, kes, kesişim, birleşim, fark, kaynaştır, konuma göre birleştir ve diğerleri (11 araç).
- **Raster ve arazi:** 22 araç. Raster hesaplayıcı, yeniden sınıflandırma, komşuluk ve bölge istatistiği; eğim, bakı, gölgeli kabartma, eğrilik, eş yükselti; çukur doldurma, akış yönü ve birikimi, akarsu ağı, havza; enterpolasyon, yoğunluk, uzaklık, maliyet uzaklığı ve en ucuz yol; kesme ve dönüştürme. Su akışı, havza ve en ucuz yol gibi bütün yüzeyi gerektiren araçlar yüz milyonlarca hücreyle tek seferde çalışır.
- **Derin öğrenme:** örnek alan çizme paneli; program içinde model eğitme (nesne algılama ve piksel sınıflandırma, var olan modelin üstüne eğitme); modeli başka görüntülerde çalıştırma, nesne sınırı ya da kutu çıkarma, doğruluk raporu; YOLO ve bölütleme ONNX modellerini açma; örnekleri YOLO, COCO ve Pascal VOC olarak dışa aktarma.
- **Hazır modeller:** Görüntü > Hazır model kütüphanesi. Tarla sınırı ([Fields of The World](https://huggingface.co/fieldsoftheworld/ftw-q)), LiDAR nokta bulutu sınıflama ([FRACTAL](https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet), IGN Fransa, Etalab 2.0) ve yazıyla nesne arama ([Git-RSCLIP](https://huggingface.co/lcybuaa/Git-RSCLIP-base), Apache 2.0) yanında örnek çizmeden çalışan beş model daha: 15 sınıflı arazi örtüsü ([FLAIR](https://huggingface.co/IGNF/FLAIR-INC_rgb_15cl_resnet34-unet), IGN Fransa, Etalab 2.0), ağaç bulma ([DeepForest](https://huggingface.co/weecology/deepforest-tree), Weecology, MIT), tek tek bina bulma ([HOT dinov3s-buildings](https://huggingface.co/hotosm/dinov3s-buildings), Humanitarian OpenStreetMap Team, CC BY 4.0; omurgası Meta DINOv3 lisanslı), araç bulma (Pafta'nın eğittiği model, CC BY 4.0; veri: Makrigiorgis, Kolios ve Kyrkou, KIOS Kıbrıs Üniversitesi; Puertas, De-Las-Heras ve Sánchez-Soriano, İspanya; başlangıç ağırlıkları IGN FLAIR) ve sınır çıkarma ([SAM 2.1](https://huggingface.co/vietanhdev/segment-anything-2.1-onnx-models), Meta AI, Apache 2.0). Modeller pakette değildir, istenince iner ve özeti denetlenir. **Akıllı çiz** ile görüntüde tıklanan nesnenin sınırı kendiliğinden çizilir.
- **Bina değişimi:** aynı yerin iki tarihli görüntüsünden yeni yapılan, yok olan ve değişen binaları örnek çizmeden bulma; emin olmadığı binaları “denetle” diye ayırır.
- **Sınıflandırma:** 6 eğitimli yöntem ve eğitimsiz sınıflandırma, nesne tabanlı sınıflandırma, örnek ayrılığı, denetim noktası ve hata matrisi, temizleme, birleştirme, elle düzeltme, sınıf alanları, iki tarih arasında sınıf değişimi.
- **Görüntü:** bant ve konumlandırma araçları, coğrafi referanslama penceresi. NDVI ve diğer indeksler, bant birleştirme, mozaik, keskinleştirme, temel bileşenler, süzgeçler, değişim algılama, eğitimli ve eğitimsiz sınıflandırma, doğruluk değerlendirme, parçalama, ONNX modeliyle derin öğrenme, RPC ortofoto. Sınıflı rasterlerin adları ve renkleri Görünüm penceresinden değişir.
- **Uydu hazırlama:** Landsat (MTL) ve Sentinel-2 (MTD) sahnesini tek adımda yüzey yansımasına çevirme, bulut ve gölge ayıklama, yüzey sıcaklığı. Altı keskinleştirme yöntemi (uyarlamalı Gram-Schmidt dahil) ve kalite tablosu.
- **Uydu arşivi:** Sentinel-2 görüntüsünü üyeliksiz arama, alandaki gerçek bulut oranına göre seçme ve yalnızca alanı indirme; birkaç günden bulutsuz görüntü; tarla başına indeks zaman grafiği.
- **Kaydırmalı karşılaştırma:** iki katman arasında sürüklenen perde.
- **Radar:** Sentinel-1 GRD kalibrasyonu, konumlandırma ve yükseklik verisiyle arazi düzeltmesi, benek süzgeçleri (Lee, geliştirilmiş Lee, Frost, gamma MAP, çok tarihli), dB, bileşim, su ve taşkın haritası.
- **Hiperspektral:** tayf eşleştirme, hedef arama (ACE, MF), karışım çözme, MNF, sıra dışı piksel (RX), süreklilik giderme, tayf tablosu. Tayf kitaplığı: 268 malzemenin (mineral, bitki, su ve kar, insan yapımı) 705 laboratuvar ve arazi tayfıyla örneksiz malzeme haritası ve örnek alanı tanıma ([USGS Spectral Library](https://pubs.usgs.gov/ds/2006/231/), Clark ve diğerleri).
- **Zemin hareketi:** hazır InSAR ürünlerini (ASF HyP3, COMET LiCSAR) açma; santimetre olarak bakış yönünde ya da düşey hareket, girişim deseni, güvenilirlik; iki geçişten düşey ve doğu-batı hareket; bina, mahalle ya da hat başına özet; çöken ve yükselen bölgelerin sınırı.
- **Değişim:** CVA, IR-MAD ve radar log oranı, ışınım eşitleme, zaman serisi eğilimi.
- **Drone:** GPS konumlu drone fotoğraflarından nokta bulutu (.laz), yüzey modeli, ortofoto ve fotoğraf kaplamalı 3B model (.glb ve .obj) (Görüntü menüsünde). Çok bantlı kameralarda (MicaSense, DJI) yansıtım ortofotosu ve NDVI. İsteğe bağlı yer kontrol noktaları, kamera kalibrasyonu, fotoğraf başına hata tablosu.
- **Ağ ve konum:** 14 araç ve haritaya tıklayarak rota çizen panel. Rota ve yol tarifi, en iyi durak sırası, hizmet alanı, en yakın tesis, maliyet matrisi, tesis yeri seçimi, araç rotaları, ağ denetimi; internetsiz ya da çevrimiçi adres eşleme; dengeli bölge tasarımı, Huff pazar payı, Thiessen alanları, alana göre özet.
- **3B:** 18 araç, 3B sahne ve kesit penceresi. Sahnede harita araziye serilir, binalar kat ya da yükseklik alanıyla yükselir, 3B yüzeyler ve nokta bulutları kendi yüksekliğiyle görünür; resim ve glTF olarak kaydedilir. Sahnenin içinde nesne seçme, bina, çizgi ve nokta çizme, taşıma, yükseltme, silme ve geri alma; gölgeler, tarih ve saate göre güneş; kamera kareleri, çevresinde dönme, hat boyunca uçuş ve MP4/GIF kaydı. TIN, kazı ve dolgu hacmi, kesit, görüş hattı, görünür alan, güneşlenme; LiDAR'da zemin ayırma, arazi ve yüzey modeli, bina çıkarma, kesme ve süzme.
- **İstatistik:** 14 araç. Kriging (hata yüzeyi ve çapraz doğrulamayla; yükseklik gibi yardımcı rasterle, eş kriging ve deneysel Bayes türleri dahil), mekânsal özilinti, sıcak nokta (Gi*), yerel Moran, Ripley K, dağılım ölçüleri, yoğunluğa ve benzerliğe göre kümeleme, regresyon, yerel regresyon (GWR), rastgele orman, uzay-zaman sıcak noktaları.
- **Grafikler ve zaman:** haritayla ortak seçimli 7 grafik türü (histogram, çubuk, saçılım, zaman çizgisi, kutu, ısı tablosu, normal dağılım denetimi); PNG, SVG ve CSV çıktısı. Zaman çubuğu tarihli katmanları adım adım oynatır, GIF olarak kaydeder.
- **Paylaşım:** haritaları, verileri ve sayfaları tek dosyada toplayan proje paketi; tarayıcıda açılan tek dosyalık web haritası; ağda WMS ve OGC API - Features yayını; katman görünümü dosyaları.
- **Veri dönüştürme:** dosyaları toplu dönüştürme, alanları eşleyerek dönüştürme, katmana başka şemadaki veriyi ekleme.
- **Veri kalitesi:** öznitelik, geometri ve topoloji kuralları; hatalar haritada katman olarak görünür, HTML raporu alınır. Kurallar projeyle saklanır.
- **İş akışı:** adım listesi, sorumlu ve notlar; adımın aracı panelden açılır ve çalışınca adım kendiliğinden biter. İşlem geçmişinden de oluşturulur.
- **Sektör:** 26 araç. Ölçülü yol ve kilometraj, olay tabloları, kalibrasyon; pist engel yüzeyleri ve engel denetimi; Türkiye pafta bölümlemesi, grid, genelleştirme; iskandil seyreltme, derinlik alanları, omurga altı açıklığı, taban şekilleri; plandan oda çıkarma ve katlar arası rota.
- **Otomasyon:** aranabilir araç kutusu, toplu çalıştırma, yeniden açılabilen işlem geçmişi, kutularla model kurma (her il, dosya ya da değer için tekrar; koşullu adımlar), Python penceresi, eklentiler.
- **Çıktı:** PDF ya da PNG. PDF koordinat taşır; Acrobat, Avenza Maps ve CBS programları konumu okur. Koordinatlı PDF haritalar da açılır, koordinatsız olan elle yerleştirilir.

### Düzenlemeler nereye kaydedilir?

- **Projeyi kaydet:** değişiklikler `<proje>_veri.gpkg` dosyasına yazılır, kaynak dosya değişmez.
- **Değişiklikleri kaynağa kaydet:** `.gdb`, GeoPackage, Shapefile ve GeoJSON için kaynağı günceller. Önce tarihli bir yedek alır ve yazılanı doğrular.
- `.gdb` ve GeoPackage için yalnızca değişen kayıtlar yazılır; alt türler, ilişkiler, değer listeleri ve GlobalID korunur.
- Eğri ya da M değeri içeren ya da bir topolojiye bağlı katmanlarda geometri değişikliği kaynağa yazılmaz. Bunlar için "Dışa aktar" kullanılır.
- ArcGIS 9 biçimindeki `.gdb` dosyaları açılır ama değiştirilemez.

### Otomasyon

- **Model:** Analiz > Yeni model. Modeller `.paftamodel` dosyasına kaydedilir ve Python betiğine çevrilebilir. İşlem geçmişinden de model oluşturulabilir.
- **Python:** `pafta` nesnesi araçlara ve haritadaki katmanlara erişir. Yardım için pencerede `pafta.yardim()` yaz.
- **Zamanlanmış iş:** `Pafta.exe --betik is.py` betiği pencere açmadan çalıştırır ve çıktıyı `is.log` dosyasına yazar. Windows Görev Zamanlayıcı ile kullanılabilir. Örnek: [docs/ornek_betik.py](docs/ornek_betik.py)
- **Eklenti:** Analiz > Eklentiler. `kur(eklenti)` işlevi olan bir `.py` dosyası araç kutusuna yeni araç ekler. Yalnızca onayladığın eklentiler çalışır; dosya değişirse onay yeniden istenir.

Sonraki adımlar: [docs/PLAN.md](docs/PLAN.md)

## Çalıştırma

Hazır Windows paketi: **Actions > Windows > son başarılı çalışma > Pafta-Windows**. Zip dosyasını aç ve `Pafta.exe` dosyasını çalıştır.

Kaynaktan (Python 3.13):

```
pip install -r requirements.txt
python -m pafta
```

Testler: `pip install pytest`, ardından `python -m pytest`. PostGIS testleri için `PAFTA_PG=sunucu:kapı:veritabanı:kullanıcı:parola` tanımla. Bu testler `dene` ve `pafta` şemalarını siler; yalnızca boş bir deneme veritabanında çalıştır.

## Kod düzeni

- `pafta/core.py`: veri, analiz, proje dosyası (arayüzden bağımsız)
- `pafta/edit.py`: geometri düzenleme, geri alma, alan hesaplama, kaynağa kayıt
- `pafta/gdb.py`, `pafta/rowsave.py`: veritabanı kuralları ve kayıt bazında yazma
- `pafta/postgis.py`: PostGIS bağlantısı, çakışma denetimi ve sürümler
- `pafta/topology.py`: topoloji kuralları ve düzeltme
- `pafta/raster.py`, `pafta/kernels.py`, `pafta/rastertools.py`: raster hesapları, derlenen hücre döngüleri ve Raster menüsündeki araçlar
- `pafta/network.py`, `pafta/geocode.py`, `pafta/territory.py`, `pafta/osm.py`: yol ağı, adres eşleme, bölge ve pazar hesapları, OpenStreetMap dosyaları
- `pafta/nettools.py`, `pafta/routeui.py`: ağ ve konum araçları, rota paneli
- `pafta/imagery.py`, `pafta/imagetools.py`, `pafta/georefui.py`: görüntü işleme, araçları ve coğrafi referanslama penceresi
- `pafta/surface.py`, `pafta/cloud.py`, `pafta/multipatch.py`: TIN, hacim, görünürlük; nokta bulutu; ArcGIS'in 3B yüzeyleri
- `pafta/tools3d.py`, `pafta/scene3d.py`, `pafta/sceneui.py`: 3B araçları, sahne motoru, sahne ve kesit pencereleri
- `pafta/sceneedit.py`, `pafta/flight.py`, `pafta/meshmodel.py`: sahnede düzenleme; kamera yolu ve video; kaplamalı 3B model
- `pafta/geostat.py`, `pafta/spatialstat.py`, `pafta/timestat.py`, `pafta/stattools.py`: kriging, mekânsal istatistik, zaman hesapları ve İstatistik menüsündeki araçlar
- `pafta/charts.py`, `pafta/chartui.py`, `pafta/timeui.py`: grafik hesapları, grafik penceresi, zaman çubuğu
- `pafta/package.py`, `pafta/webmap.py`, `pafta/webmap.html`, `pafta/server.py`: proje paketi, web haritası, ağda yayın
- `pafta/quality.py`, `pafta/convert.py`, `pafta/workflow.py`, `pafta/shareui.py`: veri kalitesi, dönüştürme, iş akışı ve pencereleri
- `pafta/linear.py`, `pafta/aviation.py`, `pafta/topo.py`, `pafta/maritime.py`, `pafta/indoor.py`, `pafta/sectortools.py`: sektör hesapları ve Sektör menüsündeki araçlar
- `pafta/tools.py`, `pafta/toolui.py`: araç kutusu, toplu çalıştırma, geçmiş, Python penceresi
- `pafta/model.py`, `pafta/modelui.py`: model motoru ve model kurucu
- `pafta/script.py`: `pafta` Python nesnesi, eklentiler, komut satırı
- `pafta/render.py`: harita çizimi
- `pafta/symbology.py`: sınıflandırma ve renk rampaları
- `pafta/online.py`: XYZ, WMS, WMTS, WFS
- `pafta/layout.py`, `pafta/layoutui.py`: sayfa düzeni ve tasarımcısı
- `pafta/widgets.py`: tuval, tablo, pencereler
- `pafta/window.py`: ana pencere ve araç listesi
