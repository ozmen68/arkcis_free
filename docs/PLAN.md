# İşlev haritası ve plan

Hedef: ArcGIS Pro'nun tüm işlevlerini kendi kodumuz ve tasarımımızla sunan bağımsız bir masaüstü uygulaması.

## Kurallar

- Kaynak: Esri'nin herkese açık belgeleri, açık biçimler ve açık kaynak kitaplıklar.
- Kurulu ArcGIS Pro incelenmez. [Esri Ana Sözleşmesi](https://esri.com/content/dam/esrisites/media/legal/ma-full/ma-full.pdf) B.1(d) derlenmiş ürünlerde tersine mühendisliği yasaklar.
- Esri kodu, simgesi, ekran tasarımı ve marka adı kullanılmaz.
- Her aşama Windows'ta test edilmiş, çalışan bir sürümle biter.

## Aşamalar

| Aşama | Kapsam | Durum |
| --- | --- | --- |
| 1. Görüntüle ve analiz et | Veri açma, harita, katman, tablo, 11 analiz aracı, tek sayfa çıktı | Hazır (0.1) |
| 2. Düzenle | Çizim, köşe düzenleme, yakalama, geri alma, alan hesaplama, tablo birleştirme, kaynağa güvenli kayıt | Hazır (0.2) |
| 3. Haritacılık | Dereceli semboller, sınıflandırma, ifadeyle etiket, sayfa düzeni, seri pafta, XYZ/WMS/WMTS/WFS | Hazır (0.3) |
| 4. Veritabanı | Çoklu harita, değer listeleri, ilişkiler, 12 topoloji kuralı, kayıt bazında kaynağa yazma, PostGIS, çok kullanıcılı düzenleme ve sürümler | Hazır (0.4) |
| 5. Raster ve arazi (Spatial Analyst) | Raster hesaplama, eğim, bakı, gölgeleme, eşyükselti, enterpolasyon, hidroloji, maliyet uzaklığı, yoğunluk | Hazır (0.5) |
| 6. Otomasyon | Araç kutusu, model kurucu, Python penceresi, toplu işlem, eklenti sistemi | Hazır (0.6) |
| 7. Görüntü (Image Analyst, Reality) | Bant işlemleri, sınıflandırma, coğrafi referanslama, ortofoto, derin öğrenme | Hazır (0.7) |
| 8. Ağ ve konum (Network Analyst, StreetMap, Business Analyst, Territory Design) | Rota, hizmet alanı, tesis yerleştirme, adres eşleme, bölge tasarımı, OpenStreetMap dosyaları | Hazır (0.8) |
| 9. 3B (3D Analyst) | 3B sahne, TIN, LiDAR, görünürlük, hacim | Hazır (0.9) |
| 10. İstatistik (Geostatistical Analyst) | Kriging, mekânsal istatistik, kümeleme, regresyon, zaman ve grafikler | Hazır (0.10) |
| 11. Paylaşım ve iş akışı (Publisher, Data Interoperability, Data Reviewer, Workflow Manager) | Harita paketi, web yayını, veri dönüştürme, kalite denetimi, iş akışı | Hazır (0.11) |
| 12. Sektör araçları (Indoors, Aviation, Maritime, Bathymetry, Linear Referencing, Topographic Mapping) | Bina içi, havacılık, denizcilik, batimetri, doğrusal referans, topoğrafik üretim | Hazır (0.12) |
| 13. Drone (Reality) | Drone fotoğraflarından nokta bulutu, yüzey modeli ve ortofoto | Hazır (0.13) |
| 14. Derin öğrenme ve sınıflandırma | Örnek çizme, model eğitme, nesne algılama, piksel ve nesne tabanlı sınıflandırma, doğruluk | Hazır (0.14) |
| 15. Hazır modeller | Önceden eğitilmiş arazi örtüsü, ağaç ve sınır modelleri; tıklayarak çizim; hazır modeli kendi örneklerine uyarlama | Hazır (0.15) |
| 16. İleri görüntü işleme | Atmosferik düzeltme, radar (SAR), hiperspektral analiz, Gram-Schmidt ve diğer keskinleştirme yöntemleri, gelişmiş değişim algılama | Hazır (0.16) |
| 17. Derin öğrenme ve radar tamamlama | Radarda arazi düzeltmesi, ekran kartıyla hızlandırma, hazır bina modeli, dik açılı bina sınırı, ağaç modelini kendi örneklerine uyarlama | Hazır (0.17) |
| 18. 3B düzenleme ve model | Sahnede çizim ve düzenleme, gölge, güneş saati, animasyon ve video, drone'dan kaplamalı 3B model; araç bulma modeli | Hazır (0.18) |
| 19. Analiz | Milyarlarca hücreye kadar büyük rasterler, yardımcı veriyle ve Bayes kriging, modellerde tekrar (döngü) ve koşul | Hazır (0.19) |
| 20. Görüntü ve yapay zekâ | Uydu görüntüsü bulma ve bulutsuz birleştirme, kaydırmalı karşılaştırma, indeks zaman grafiği, tarla sınırı, çok bantlı drone, yazıyla nesne arama, nokta bulutunu yapay zekâyla sınıflama | Hazır (0.21) |
| 21. Tayf ve zemin hareketi | Mineral ve bitki tayf kitaplığı; hazır InSAR sonuçlarını açma ve yorumlama | Hazır (0.21) |
| 22. Günlük harita araçları | Arama kutusu, yer imleri, katman süzgeci, otomatik kayıt ve kurtarma, beş yeni gösterim, OpenStreetMap verisi indirme, karo paketi, konumlu PDF, NetCDF ve GRIB | Hazır (0.22) |
| 23. Türkiye'de ölçme ve imar | Nokta listeleri, özet çizelgesi, ortak noktalarla dönüşüm, sayıyla çizim, ölçülendirme, ifraz, tevhid, 18. madde uygulaması, aplikasyon ve röperli kroki | Hazır (0.23) |
| 24. Arazi, su ve afet | Su baskını ve su düzeyi çubuğu, dere taşkını, yer şekilleri, arazi indeksleri, sırt ve alt havzalar, RUSLE toprak kaybı, heyelan duyarlılığı, yükseklik modelini ve nokta bulutunu elle düzeltme | Hazır (0.24) |
| 25. 3B kent ve saha | CityGML, CityJSON, IFC, 3D Tiles ve glTF açma, CityJSON yazma, internetten COPC okuma, telefonla veri toplama, konumlu ve 360° fotoğraflar | Hazır (0.25) |
| 26. Bina değişimi | Hazır bina modeliyle iki tarihli görüntüde yeni yapılan, yok olan, değişen ve denetlenmesi gereken binalar | Hazır (0.26) |
| 27. Kullanım kılavuzu | Türkçe adım adım anlatımlar, internetsiz "nasıl yapılır" araması, her araç için açıklama sayfası, PDF | Sürüyor (0.27) |

Uzantı adları [Esri'nin uzantı listesinden](https://doc.esri.com/en/arcgis-pro/latest/get-started/overview-of-extensions-in-arcgis-pro.html) alındı. Aşama sırası bizim kararımız: sonraki aşamalar öncekilerin üzerine kurulur.

## Bilinen eksikler

- Var olan alt türler okunur, uygulanır ve korunur; yeni alt tür oluşturulamaz. ArcGIS'in iç sistem tablosunu değiştirmek gerekir ve sonucu ArcGIS'te doğrulayamıyoruz.
- ArcGIS topolojisine ya da ağına bağlı, eğri ya da M değerli katmanlarda geometri değişikliği kaynağa yazılmaz.
- Hidroloji, maliyet uzaklığı, uzaklık, eş yükselti ve dönüştürme araçları en çok 2 milyar hücreyle çalışır. Belleğe sığmayan ara veriler geçici klasörde tutulur; bu hem disk yeri ister hem de işi yavaşlatır. 400 milyon hücreyle denendi, daha büyüğü denenmedi. Görüş alanı, kazı-dolgu ve denizcilik araçlarının sınırı 40 milyon hücredir.
- 3B (multipatch) katmanlar açılır ve 3B sahnede görünür; ama yüzeyleri değiştirilip kaynağa geri yazılamaz, dokuları (kaplama resimleri) okunmaz.
- 3B sahne 0.9'da Windows'ta yazılımsal sürücüyle denendi, gerçek ekran kartıyla denenmedi. Sonraki derlemelerde sahne testleri Linux'ta çalışır.
- 3B sahne haritanın o anki görünümünü gösterir ve OpenGL 3.2 destekli ekran kartı ister. Zemin altı görünümü yoktur. Sahnede bina, çizgi ve nokta çizilir; tek tek köşe taşıma haritada yapılır, 3B yüzler (multipatch, kaplamalı model) sahnede düzenlenemez. Gölgeler ekrandaki görüntü üzerinden hesaplanır, resme ve videoya da çıkar. Nokta bulutundan en çok 2 milyon nokta gösterilir; araçlar dosyanın tamamını kullanır.
- Kriging sonucu en çok 100 milyon hücredir. Yardımcı veriyle kriging tek bir yardımcı değişken alır. Deneysel Bayes kriging diğerlerinden yaklaşık 15 kat yavaştır ve veriyi normal dağılıma dönüştürmez. Gösterge (indicator) ve alansal kriging yoktur.
- Yerel regresyon (GWR) en çok 10.000, bitişik gruplama 30.000, Ripley K 20.000 nesneyle çalışır.
- Zaman çubuğu tek bir tarih alanını izler; başlangıç ve bitişi ayrı alanlarda tutulan kayıtları süre boyunca göstermez.
- Güneşlenme en çok 4 milyon hücreyle, TIN en çok 2 milyon noktayla çalışır.
- Drone işleme, aşağı bakan fotoğraflar içindir. Ortofotoda bina arkasında kalan yerler ayrıca denetlenmez, yüksek yapıların kenarı kayabilir. Kaplamalı 3B model yüzey modelinden üretilir: çatı, zemin ve araçlar gerçeğe yakındır, ama ağaçlar perde gibi aşağı iner, saçak altı ve köprü altı gibi üstü kapalı yerler oluşmaz. Yalnızca Pafta'nın ürettiği .glb dosyaları sahnede açılır.
- Drone kotları kontrol noktası verilmezse fotoğraftaki GPS yüksekliğine dayanır; bu yükseklik metrelerce sapabilir. Tek hat halindeki uçuşlar kontrol noktası ister.
- Hazır ve eğitilmiş modeller Windows'ta ekran kartıyla (DirectML) çalışır, uygun kart yoksa işlemciye döner. Gerçek bir ekran kartında henüz denenmedi. Model eğitimi yalnızca işlemcide yapılır.
- Hazır modeller ilk kullanımda huggingface.co adresinden iner. Arazi örtüsü modeli Fransa'da, ağaç modeli ABD'de eğitildi; Türkiye görüntüsünde denenmedi. Bina modeli Antakya ve Kahramanmaraş'ın 30 cm uydu görüntüsünde gözle denetlendi, sayısal doğruluğu ölçülmedi; sık mahallede bazı binaları böler, yüksek binalarda cepheyi çatıya katabilir. Arazi örtüsünde görüntünün boş alana komşu kenarları yanlış sınıfa (çoğunlukla suya) düşebilir. Araç modeli Kıbrıs ve İspanya'nın açık verisiyle bizim eğittiğimiz bir modeldir: görmediği yerlerde sınıf ayırmadan kesinliği %92, duyarlılığı %85 çıktı; ağır taşıt sınıfı zayıftır ve 15 cm'den kaba görüntüde çalışmaz. Dosyası bu deponun `model-arac` dalındadır; depo gizli yapılırsa indirme durur.
- Ağaç modelini uyarlamak için en az birkaç görüntüde bütün ağaçların işaretlenmesi gerekir; işaretsiz bırakılan ağaç yanlış öğretir.
- Başka yazılımların modellerinden YOLO (v5, v8 ve sonrası) ile bölütleme ağları ONNX olarak açılır. ArcGIS'in `.dlpk` paketleri açılmaz. Video üzerinde derin öğrenme yoktur.
- Uydu arşivinde yalnızca Sentinel-2 vardır (2016 sonundan beri). Bulut maskesi ince bulutu ve gölge kenarını kaçırabilir.
- Tarla sınırı modeli 10 m'lik uydu görüntüsünden çalışır; küçük ve bitişik tarlaları birleştirebilir. Sonuç kadastro sınırı değildir.
- Bina değişimi aday gösterir. Kahramanmaraş (2022-2023) ve Nurdağı (2015-2019) uydu görüntülerinde yalnızca gözle denetlendi, sayısal doğruluğu ölçülmedi: enkaza dönen binaların çoğunu buldu; sık ve bitişik yapılarda “değişmiş” ve “denetle” sonuçlarında yanlış uyarı çoktur. Ayakta duran hasarlı bina gösterilmez: hasar derecesi veren, lisansı herkese açık kullanıma uygun bir model bulunamadı.
- Yazıyla nesne arama aday gösterir, sayım yapmaz: denemelerde tekne, spor sahası ve otoparkı buldu, ama bazı nesneleri atladı ve yanlış yer de gösterdi. Bina, ağaç ve otomobil için kendi modelleri kullanılmalıdır.
- Nokta bulutu modeli Fransa'nın uçak LiDAR'ıyla eğitildi. Yine Fransa'dan 24 etiketli bulutta (50 x 50 m) noktaların %97'si doğru çıktı; başka ülkede, drone ve yer tarayıcısı bulutunda denenmedi. Köprü o örneklerde yoktu, sınanmadı. Direk ve vinç gibi yapılarda zayıftır. En çok 60 milyon noktayla çalışır.
- Çok bantlı drone işleme gerçek MicaSense RedEdge-P uçuşunda denendi. DJI dosyaları yalnızca üretilmiş örnekle sınandı, gerçek DJI uçuşu denenmedi. Isıl bant ve kalibrasyon paneli fotoğrafı kullanılmaz.
- Atmosferik düzeltme karanlık nesne yöntemidir (DOS, COST). İstanbul'da resmî Sentinel-2 yüzey yansımasıyla korelasyon 0,92-0,97 çıktı; ama değerler görünür bantlarda yaklaşık 0,01-0,03, kısa dalga kızılötesinde 0,04 düşük kaldı. Kesin değer gereken işte Landsat L2SP ya da Sentinel-2 L2A ürünü kullanılmalı; program bunları da açar.
- Yüzey sıcaklığı tek ısıl bantla ve havadaki nem hesaba katılmadan bulunur; gerçek sıcaklıktan birkaç derece düşük çıkabilir.
- Radar: yalnızca Sentinel-1 GRD. Arazi düzeltmesi yükseklik verisi ister; radar gölgesi ayrıca işaretlenmez. SLC görüntülerinden InSAR hesabı yapılmaz; hazır InSAR ürünleri açılır. Su haritasında pist, geniş asfalt ve radar gölgesi su sanılabilir.
- Değişim haritası mevsim ve ekin farkını da değişim sayar; iki tarihi yılın aynı döneminden seçmek gerekir.
- Tayf kitaplığı her pikselde yalnızca en baskın malzemeyi yazar ve aday gösterir; arazi denetimi gerekir. Cuprite (Nevada) uçak görüntüsünde sahanın bilinen ana mineralleri alünit ve kaoliniti buldu, ama Çört, Nahkolit gibi az görülen adların doğruluğu denetlenmedi. Bitkiler tür düzeyinde ayrılamaz. Sentinel-2 ve Landsat'ın bantları yetmez.
- Zemin hareketi: LiCSAR düzeni ve iki geçişi birleştirme yalnızca yapay veriyle, HyP3 ise 2019 Ridgecrest depreminin gerçek ürünüyle sınandı. Hava etkisi düzeltilmez (yalnızca eğik düzlem çıkarılabilir), kuzey-güney hareket görülmez, çok tarihli zaman serisi hesabı yoktur.
- OpenStreetMap verisi tek seferde en çok 1.000 km² için iner ve genel sunucunun yoğunluğuna bağlıdır. Daha büyük alan için .pbf dosyası açılır.
- Karo paketine çevrimiçi altlıklar konmaz; paket en çok 60.000 karodur. Vektör karo paketlerinde karo sınırında bölünen nesneler parçalı gelir; resim taşıyan PMTiles açılmaz.
- Konumlu PDF'te ISO 32000 (Adobe) düzeni okunur ve yazılır; eski OGC düzenindeki PDF elle yerleştirilir. PDF'in çizgileri görüntü olarak gelir, vektöre çevrilmez.
- NetCDF ve GRIB beş gerçek dosyayla (düz, 0-360 boylamlı, düzeyli ve eğri ızgaralı) denendi. Eğri ızgara düz ızgaraya çevrilirken değerler biraz yumuşar.
- Nokta yoğunluğunda noktaların yeri rastgeledir; gerçek konum göstermez. Isı haritası ekrandaki yoğunluğa göre renklenir, yakınlaşınca renkler değişir. Web haritasında ısı haritası, pasta, çubuk ve nokta yoğunluğu sade sembolle görünür.
- 18. madde aracı ön dağıtım yapar: ortaklık payı, sınırlar ve hisseler hesaplanır, ama parselin en az cephesi ve derinliği, yapı ve değer durumu, muvafakat ve kamu yatırım alanları gözetilmez. Adalar uzun kenarına dik dilimlenir; sivri adalarda dar parsel çıkabilir. Yönetmeliğin resmî cetvel biçimi (ekleri) kullanılmaz. Yapay sahalarda (en çok 1.424 parsel, 621 ada) denendi, gerçek bir dosyayla karşılaştırılmadı.
- Daha önce ortaklık payı kesilmiş parsellerde ek kesinti, toplam oran kesintiden önceki alana göre herkeste eşitlenecek biçimde hesaplanır; yönetmelik bu hesabın formülünü vermediği için bu Pafta'nın yorumudur.
- Ortak noktalarla dönüşüm iki boyutludur; kotlar ve jeoit dönüşümü yoktur. Netcad'in NCZ çizim dosyası açılmaz, NCN nokta dosyası açılır.
- Krokiler genel bir A4 sayfasıdır, TKGM'nin resmî formu değildir.
- Rotada kavşaklardaki dönüş yasakları, canlı trafik, saat aralığı ve toplu taşıma hesaba katılmaz. Araç planı tek depoyla ve en fazla 400 siparişle çalışır.
- Türkiye için hazır adres veritabanı yoktur; adres eşleme senin yer verinle, OpenStreetMap adresleriyle ya da çevrimiçi sunucuyla yapılır.
- Modelde tekrar girdilerle, koşul adımlarla tanımlanır; “koşul sağlanana kadar yinele” türünde döngü ve model içinde model yoktur, bunlar Python betiğiyle yapılır.
- Python penceresi, o sırada süren tek bir uzun hesabı yarıda kesemez; hesap bitince durur.
- Ağda yayında parola ve WFS yoktur; yerine OGC API - Features sunulur. Yayın, başlatıldığı andaki veriyi gösterir ve Pafta kapanınca durur.
- Web haritası en fazla 200.000 nesne ve 80 MB olabilir. OpenStreetMap altlığı, diskten açılan sayfada sunucu tarafından reddedilebilir.
- DXF çıktısı yalnızca çizimi taşır, öznitelikler yazılmaz.
- Kaydedilmemiş düzenlemesi olan bir katman pakete girerken değer listeleri gibi veritabanı kurallarını taşımaz.
- İş akışı tek bilgisayarda çalışır; kişilere görev dağıtan bir sunucu yoktur.
- Yol ölçüleri M koordinatı olarak değil, `ölçü_tablosu` alanında saklanır. ArcGIS'e ölçülü yol olarak geri yazılmaz; olaylar nokta ve çizgi olarak aktarılabilir.
- Havacılık yüzeyleri ICAO Ek 14'ün 2030 öncesi ölçülerini kullanır; iç yaklaşma, iç geçiş ve pas geçme yüzeyleri ile yeni OFS/OES yüzeyleri yoktur. Sonuçlar resmî yayınla karşılaştırılmalıdır.
- Deniz haritaları (S-57) açılır ama S-52 gösterimiyle çizilmez; S-57 ve S-101 üretimi yoktur.
- 1:10.000 paftalar 01'den 25'e, sol üstten başlayıp satır satır sağa doğru numaralanır; incelenen kaynaklar bu dizilişte tam tutarlı değildir.
- Bina içi rota, koridor çizgilerinin çizilmiş olmasını ister. Canlı konum izleme yoktur.

## Dış veriye ya da hizmete bağlı olanlar

Bunlar yalnızca yazılımla karşılanamaz; açık bir karşılık seçilecek:

- StreetMap Premium ve Business Analyst verileri: OpenStreetMap ve açık istatistikler
- ArcGIS Online ve Enterprise hizmetleri: PostGIS ve açık OGC servisleri
- `.aprx`, `.lyrx` gibi Esri proje dosyaları: ne kadarının açılabileceği araştırılacak
- Su baskını durgun su hesabıdır: akış hızı, süre, kanal kapasitesi ve yağış-akış modeli yok.
- Heyelan duyarlılığı yalnızca yapay veriyle ve bilinen yanıtla sınandı; gerçek bir heyelan envanteriyle denenmedi. RUSLE için R ve K değerleri kullanıcıdan istenir.
- Nokta bulutunu elle düzenleme en çok 60 milyon noktalık dosyayla çalışır.
- Kent ve yapı modelleri 3B sahnede görünür ama kaplama resimleri (CityGML) okunmaz; kaynağına geri yazılmaz. IFC'de yalnızca gövde, kat, malzeme ve hacim alınır.
- 3D Tiles yalnızca bilgisayardaki dosyadan açılır; nokta bulutu, çoğaltılmış nesne (i3dm) ve örtük (implicit) karolar atlanır, KTX2 ve meshopt sıkıştırması okunmaz.
- Telefonla toplamada sayfa sahadayken açık kalmalı; bağlantı yokken yeniden açılmaz. Telefon sertifika uyarısı verir. Yalnızca nokta toplanır; gerçek bir telefonla henüz denenmedi.
- Kılavuz araması sözleri ve eş anlamlılarını karşılaştırır, cümleyi anlamaz; alışılmadık bir anlatımda doğru konu ilk sırada çıkmayabilir. Anlatımlarda ekran görüntüsü yoktur.
