"""Kullanım kılavuzunun metni.

# bölüm, ## konu, "? " kullanıcının sorabileceği sözler (noktalı virgülle), "1. " adım, "- " madde, "! " uyarı,
"> " ilgili konular (noktalı virgülle). [Menü > Komut] menü bağlantısı, {Düğme} araç çubuğu düğmesidir; ikisi de sınanır.
“Tırnak içindeki” pencere yazıları programdaki yazıyla aynı olmalıdır."""

TEXT = """
# Başlangıç

## İlk adımlar: ekranı tanı
? nereden başlamalıyım; arayüz; ekran bölümleri; ilk kullanım; program nasıl kullanılır; paneller; yeni başlayan
Pafta'da iş, haritaya veri eklemekle başlar. Eklediğin her veri solda bir katman olarak görünür.
1. [Dosya > Altlık ekle: OpenStreetMap] ile haritaya bir altlık koy.
2. Üstteki arama kutusuna gitmek istediğin yerin adını yazıp Enter'a bas.
3. [Dosya > Veri aç] ile kendi dosyanı ekle ya da dosyayı haritanın üzerine sürükle.
4. [Dosya > Projeyi kaydet] ile çalışmanı sakla.
- **Katmanlar** paneli soldadır. Üstteki katman haritada öndedir; sırayı sürükleyerek değiştir, işaret kutusuyla gizle.
- **Araç çubuğunda** haritayı gezme, seçme, ölçme ve çizme düğmeleri vardır.
- **Alt satır** imlecin koordinatını, ölçeği ve harita koordinat sistemini gösterir.
- Bir aracı bulamıyorsan [Analiz > Araç kutusu] penceresinde adını ara ya da bu kılavuza ne yapmak istediğini yaz.
> Veri açma; Haritada gezinme; Projeyi kaydetme ve geri açma

## Haritada gezinme
? yakınlaştırma; harita ölçeğini ayarla; uzaklaştırma; haritayı kaydırma; ölçek değiştirme; bütün haritayı görme; katmana git; zoom
1. {Kaydır} düğmesi seçiliyken haritayı sürükle. Fare tekerleği yakınlaştırır ve uzaklaştırır.
2. {Yakınlaş} düğmesiyle bir kutu çizersen harita o kutuya yaklaşır.
3. [Harita > Tümünü göster] bütün katmanları ekrana sığdırır.
4. Soldan bir katman seçip [Katman > Katmana yakınlaş] komutunu verirsen yalnızca o katman ekrana gelir.
5. Belirli bir ölçek için alt satırdaki ölçek kutusuna 1:5.000 gibi bir değer yazıp Enter'a bas.
> Yer, koordinat ya da kayıt arama; Yer imleri

## Projeyi kaydetme ve geri açma
? kaydet; proje dosyası; pafta uzantısı; çalışmamı saklama; projeyi açma; kaldığım yerden devam
1. [Dosya > Projeyi kaydet] komutunu ver, ilk seferde bir ad ve yer seç. Dosyanın uzantısı `.pafta` olur.
2. Sonra [Dosya > Proje aç] ile aynı dosyayı aç.
- Proje; katmanların yerini, görünümünü, sayfa düzenlerini ve yer imlerini saklar. Kaynak dosyaların kopyasını almaz.
- Katmanlarda yaptığın düzenlemeler, projenin yanındaki `<proje>_veri.gpkg` dosyasına yazılır. Kaynak dosya değişmez.
! Projeyi başka bilgisayara taşıyacaksan yalnızca `.pafta` dosyası yetmez. Bunun için proje paketi oluştur.
> Düzenlemeleri kaynak dosyaya yazma; Projeyi başka bilgisayara taşıma; Program kapandı, çalışmamı kurtarma

## Program kapandı, çalışmamı kurtarma
? elektrik kesildi; kaydetmeden kapattım; program çöktü; dondu; kaydetmeden kapandı; otomatik kayıt; yedek; kurtarma; kaybolan çalışma
Pafta açık çalışmanı üç dakikada bir yedekler.
1. Pafta'yı yeniden aç. Kaydedilmemiş çalışma varsa program bunu sorar.
2. “Geri aç” düğmesine bas.
3. Çalışman gelince [Dosya > Projeyi kaydet] ile kalıcı olarak kaydet.
- “Daha sonra” yedeği saklar ve bir dahaki açılışta yeniden sorar. “Hepsini sil” yedekleri siler.

## Yer, koordinat ya da kayıt arama
? yer bulma; adres arama; koordinata git; koordinat girerek nokta bulma; parsel ara; il ilçe bul; enlem boylam; arama kutusu
1. [Harita > Yer ara] komutunu ver ya da sağ üstteki arama kutusuna tıkla.
2. Şunlardan birini yazıp Enter'a bas:
- Bir yer adı: `Kızılay Ankara`
- Enlem ve boylam: `39.92, 32.85`
- UTM ya da haritanın kendi metre koordinatı
- Bir harita bağlantısı
- Açık katmanlardaki bir kayıt, örneğin parsel numarası
! Yazdığın metin koordinat ya da kayıt değilse OpenStreetMap'in arama sunucusuna gönderilir. Gizli bilgi yazma.
> Yer imleri; Adresleri haritaya işleme

## Yer imleri
? yer imi; yer imi ekleme; sık kullanılan yer; görünümü saklama; bookmark; yeri kaydetme; aynı yere dönme
1. Haritayı saklamak istediğin yere ve ölçeğe getir.
2. [Harita > Bu görünümü yer imlerine ekle] komutunu ver ve bir ad yaz.
3. Oraya dönmek için **Harita > Yer imleri** menüsünden adını seç.
- Yer imleri projeyle birlikte saklanır.

## Uzunluk ve alan ölçme
? mesafe ölçme; kaç dönüm; arsa alanı; metre; iki nokta arası uzaklık; dönüm; hektar; alan hesabı; cetvel; ölçüm
1. Uzunluk için {Uzunluk}, alan için {Alan} düğmesine bas.
2. Haritada noktaları sırayla tıkla. Sonuç alt satırda görünür.
3. Çift tıklayarak bitir.
- Bir katmandaki bütün nesnelerin ölçüsünü tabloya yazmak için [Analiz > Alan ve uzunluk ekle] aracını kullan.
> Alan hesaplama: formülle sütun doldurma; Kenarları ölçülendirme

## Birden çok harita ile çalışma
? yeni harita sekmesi; ikinci harita; haritalar arası geçiş; aynı projede iki harita
1. [Harita > Yeni harita] komutunu ver ve bir ad yaz.
2. Aynı katmanlarla başlamak istersen “Etkin haritanın katmanlarını da ekle” kutusunu işaretle.
3. Haritalar arasında, haritanın üstündeki sekmelerle geç.
- Adı değiştirmek için sekmeye çift tıkla. Silmek için [Harita > Haritayı sil] komutunu kullan; kaynak dosyalar silinmez.

# Veri açma ve katmanlar

## Veri açma
? shp açma; csv içindeki enlem boylamdan nokta yapma; koordinatlı excel; autocad çizimi açma; excel dosyası ekleme; shapefile; geojson; kml; dxf; dwg; csv; excel; tif; geotiff; dosya ekleme; katman ekleme; veri yükleme; hangi formatlar; gpx
1. [Dosya > Veri aç] komutunu ver ve bir ya da birkaç dosya seç. Dosyaları haritaya sürükleyip bırakabilirsin de.
2. Dosyada birden çok katman varsa listeden istediklerini işaretle.
- Vektör: Shapefile, GeoPackage, GeoJSON, KML, DXF, GML, GPX, CSV, OpenStreetMap (`.osm`, `.pbf`), DGN
- Görüntü ve yükseklik: GeoTIFF ve benzeri rasterler
- Nokta bulutu: `.las`, `.laz`. 3B model: CityGML, CityJSON, IFC, `.glb`
- Tablo: Excel ve CSV. Sütun adları `x` ve `y` ya da `enlem` ve `boylam` ise kayıtlar haritaya nokta olarak düşer.
- İklim: NetCDF, GRIB. Belge: koordinatlı ya da koordinatsız PDF
! DWG dosyası doğrudan açılmaz. Çizim programında DXF olarak kaydedip onu aç.
> ArcGIS veritabanı (.gdb) açma; Katman yanlış yerde görünüyor: koordinat sistemi tanımlama; Nokta listesi (NCN, TXT, CSV) açma

## ArcGIS veritabanı (.gdb) açma
? gdb; file geodatabase; arcgis verisi; esri; arcmap; dosya veritabanı; feature class
1. [Dosya > Dosya veritabanı (.gdb) aç] komutunu ver.
2. Adı `.gdb` ile biten **klasörü** seç; içindeki dosyaları değil.
3. Listeden açmak istediğin katmanları işaretle.
- Değer listeleri, alt türler ve ilişkiler korunur.
- ArcGIS 9 biçimindeki `.gdb` klasörleri açılır ama değiştirilemez.
! ArcGIS Pro proje (`.aprx`) ve sembol (`.lyrx`) dosyaları açılmaz. Verinin kendisini aç, görünümü Pafta'da ver.
> Düzenlemeleri kaynak dosyaya yazma; Değer listesi ve ilişki tanımlama

## Altlık harita ekleme (OpenStreetMap, WMS, WMTS)
? uydu altlığı; arka plan haritası; basemap; wms ekleme; wmts; xyz; tile; karo; google; altlık
1. En kolayı [Dosya > Altlık ekle: OpenStreetMap] komutudur.
2. Bir kurumun harita servisi için [Dosya > WMS katmanı] ya da [Dosya > WMTS katmanı] komutunu ver, servis adresini yaz ve listeden katmanı seç.
3. Karo adresi biliyorsan [Dosya > XYZ karo katmanı] komutunu kullan. Adreste `{z}`, `{x}` ve `{y}` bulunmalı.
- Altlığı listede en alta sürükle; yoksa diğer katmanları örter.
! Altlıklar internet ister. Her servisin kullanım koşuluna uy.
> İnternetsiz altlık hazırlama; İnternetteki veriyi indirme (OpenStreetMap, WFS)

## İnternetteki veriyi indirme (OpenStreetMap, WFS)
? yol verisi indir; mahalle sınırı verisi; il ilçe sınırları nereden; bina verisi indir; hazır veri; ücretsiz veri; osm indir; okul hastane market noktaları; wfs; açık veri
1. Haritayı veri istediğin yere getir ve yakınlaş.
2. [Dosya > OpenStreetMap verisi indir] komutunu ver.
3. “Konular” listesinden yol, bina, su gibi başlıkları işaretle. Başka bir şey için OpenStreetMap etiketini yaz, örneğin `amenity=school`.
4. Verinin yazılacağı dosyayı seçip “İndir” düğmesine bas.
- Bir kurumun WFS servisi varsa [Dosya > WFS katmanı] ile nesneleri doğrudan indirebilirsin.
! OpenStreetMap verisini gönüllüler girer; eksik ya da eski olabilir. Kullandığın yerde kaynağını yaz.

## İnternetsiz altlık hazırlama
? çevrimdışı harita; offline; mbtiles; karo paketi; internet yokken; arazide harita; telefonda harita
1. Haritayı çevrilecek alana getir ve istediğin katmanları görünür yap.
2. [Dosya > Karo paketi (internetsiz altlık) yap] komutunu ver.
3. “En uzak düzey” ve “En yakın düzey” değerlerini seç. Her düzey dosyayı yaklaşık dört kat büyütür.
4. Dosya yerini seç ve “Yap” düğmesine bas.
- Çıkan `.mbtiles` dosyasını [Dosya > Veri aç] ile açabilir ya da telefon uygulamalarında kullanabilirsin.
! OpenStreetMap gibi çevrimiçi altlıklar pakete girmez, çünkü sunucuların kuralları toplu indirmeyi yasaklar.

## Katman yanlış yerde görünüyor: koordinat sistemi tanımlama
? katman görünmüyor; ekrana hiçbir şey gelmiyor; harita boş; veri ekledim çıkmadı; veri kaymış; yanlış yerde; koordinat sistemi yok; projeksiyon tanımlama; epsg; tanımsız; afrika açıklarında; prj
Katman haritada yoksa ya da çok uzakta duruyorsa koordinat sistemi büyük olasılıkla tanımsız ya da yanlıştır.
1. Soldan katmanı seç.
2. [Katman > Koordinat sistemini tanımla] komutunu ver.
3. Verinin **gerçekte bulunduğu** sistemin EPSG kodunu yaz.
- TUREF 3 derecelik dilimler: 5253 (27°), 5254 (30°), 5255 (33°), 5256 (36°), 5257 (39°), 5258 (42°), 5259 (45°)
- Enlem ve boylam (GPS): 4326
! Bu işlem koordinatları değiştirmez, yalnızca adını koyar. Koordinatları başka sisteme çevirmek için dönüştürme aracını kullan.
> Koordinat dönüştürme; ED50 ile ITRF arasında ortak noktalarla dönüşüm

## Koordinat dönüştürme
? ed50 wgs84; itrf; utm; projeksiyon değiştirme; reproject; coğrafi koordinata çevirme; dilim değiştirme; datum
1. [Analiz > Koordinat dönüştür] aracını aç.
2. Katmanı seç ve “Hedef EPSG kodu” kutusuna yeni sistemin kodunu yaz.
3. “Çalıştır” düğmesine bas. Sonuç yeni bir katman olarak eklenir.
- Yalnızca haritanın gösterildiği sistemi değiştirmek için [Harita > Harita koordinat sistemi] yeter; veri değişmez.
- Görüntü ve yükseklik verisi için [Raster > Dönüştür > Raster dönüştür] aracını kullan.
! Kadastro gibi santimetre doğruluğu isteyen işlerde genel dönüşüm yetmez. Ortak noktalarla dönüşüm yap.
> ED50 ile ITRF arasında ortak noktalarla dönüşüm; Katman yanlış yerde görünüyor: koordinat sistemi tanımlama

## Taranmış haritayı ya da resmi yerine oturtma
? georeferans; rektifikasyon; pafta tarama; eski harita; coğrafi referanslama; jpg haritaya ekleme; imar planı resmi; kontrol noktası
1. [Görüntü > Coğrafi referansla] komutunu ver ve taranmış görüntüyü seç.
2. Soldaki görüntüde belirgin bir yere, sonra sağdaki haritada aynı yere tıkla. Bunu görüntünün dört yanına dağılmış en az dört yerde yap.
3. Koordinatı biliyorsan “Elle nokta ekle” düğmesiyle sayıyı yaz.
4. Listede hatası büyük olan noktayı düzelt ya da sil.
5. “Görüntüyü oluştur…” düğmesine bas ve dosya yerini seç.
- Düzgün taranmış paftada benzerlik ya da 1. derece dönüşüm yeter. Kıvrılmış kâğıtta ince levha dönüşümünü dene.
> Koordinatlı PDF açma ve PDF'i yerleştirme

## Koordinatlı PDF açma ve PDF'i yerleştirme
? pdf açma; geopdf; pdf haritayı ekleme; plan pdf; pdf altlık
1. [Dosya > Veri aç] ile PDF dosyasını seç.
2. Sayfayı ve çözünürlüğü seç.
3. PDF'te koordinat varsa harita yerine oturur. Yoksa açılan pencerede birkaç noktayı göstererek yerleştir.
> Taranmış haritayı ya da resmi yerine oturtma

## Katmanı başka biçimde kaydetme
? dışa aktar; autocad dosyası yap; shp kaydet; kml yap; google earth; excel aktar; dxf kaydet; autocad; geojson; export; csv çıktı; format değiştirme
1. Soldan katmanı seç. Yalnızca bazı kayıtları istiyorsan önce onları seç.
2. [Katman > Dışa aktar] komutunu ver.
3. Dosya türünü seçip ad ver: Shapefile, GeoPackage, `.gdb`, GeoJSON, KML, DXF, Excel, CSV ve diğerleri.
- Çok sayıda dosyayı bir kerede çevirmek için [Paylaş > Dosyaları toplu dönüştür] komutunu kullan.
- Sütun adlarını ve türlerini değiştirerek kaydetmek için [Paylaş > Alanları eşleyerek dönüştür] komutunu kullan.
> Koordinat dönüştürme

## PostGIS veritabanına bağlanma
? postgresql; sunucu; veritabanı bağlantısı; çok kullanıcılı; ortak veritabanı; sürüm; enterprise; sde
1. [PostGIS > Bağlan ve tablo ekle] komutunu ver.
2. Sunucu, kapı (genellikle 5432), veritabanı, kullanıcı ve parolayı yaz, “Bağlan” düğmesine bas.
3. Listeden tabloyu seç.
4. Düzenlemeni göndermek için [PostGIS > Değişiklikleri veritabanına kaydet] komutunu ver.
- Aynı kaydı başkası da değiştirdiyse program hangisinin geçerli olacağını sorar.
- [PostGIS > Sürümler] ile ayrı bir sürümde çalışıp işin bitince ana tabloya aktarabilirsin.
! Parola kaydedilmez; program her açıldığında yeniden sorulur.

## İklim ve hava verisi açma (NetCDF, GRIB)
? netcdf; nc dosyası; yağmur haritası; grib; yağış verisi; sıcaklık haritası; meteoroloji; era5; iklim
1. [Dosya > Veri aç] ile `.nc` ya da GRIB dosyasını tek başına seç.
2. Değişkeni seç. Sıcaklık Kelvin ise °C'ye çevirme kutusunu işaretle.
3. Dosya yerini seç. Veri, her tarihi ayrı bant olan bir rastere çevrilir ve zaman çubuğu açılır.
4. Ay, mevsim ya da yıl haritası için [Raster > İklim ve hava > Döneme göre özetle] aracını kullan.
5. Bir ilin ya da noktanın grafiği için [Raster > İklim ve hava > Yerlerin zaman serisi] aracını kullan.
> Zaman çubuğu ve animasyon; Grafik çizme

# Görünüm ve etiket

## Renk ve sembol değiştirme
? rengini değiştir; renkleri kırmızı yeşil yap; çizgi kalınlığı; dolgu; saydam; sembol; nokta boyutu; stil; şeffaf; tarama
1. Soldaki listede katmana çift tıkla. Aynı pencere [Katman > Görünüm] ile de açılır.
2. “Sembol” sekmesinde rengi, çizgi kalınlığını, çizgi biçimini, nokta boyutunu ve dolgu yoğunluğunu ayarla.
3. “Uygula” düğmesine bas.
- Altındaki katmanın görünmesi için “Dolgu yoğunluğu” değerini düşür.
- Hazırladığın görünümü başka katmanda kullanmak için [Paylaş > Katman görünümünü kaydet], sonra [Paylaş > Görünüm dosyası uygula].
> Değere göre renklendirme (tematik harita); Etiket yazdırma

## Değere göre renklendirme (tematik harita)
? nüfusa göre boyama; en kalabalık ilçeler; tematik; kategorik renk; dereceli renk; choropleth; illeri renklendir; sınıflandırma; lejant; her türe ayrı renk
1. Katmana çift tıkla ve “Sembol” sekmesine geç.
2. “Gösterim” kutusundan birini seç:
- **Her değere ayrı renk:** arazi türü, ilçe adı gibi yazılı alanlar için
- **Dereceli renk:** nüfus, gelir gibi sayılar için
- **Dereceli boyut:** sayıya göre büyüyen noktalar için
3. Alanı, sınıf sayısını ve renk rampasını seç.
4. “Uygula” düğmesine bas.
- Alanları farklı büyüklükteki yerleri karşılaştırırken sayının kendisini değil yoğunluğunu kullan; örneğin km² başına nüfus.
> Isı haritası, pasta grafik ve diğer gösterimler; Alan hesaplama: formülle sütun doldurma

## Isı haritası, pasta grafik ve diğer gösterimler
? heatmap; yoğunluk haritası; pasta grafiği haritada; nokta yoğunluğu; iki değişkenli; kurallı sembol; koşula göre renk
1. Katmana çift tıkla ve “Sembol” sekmesine geç.
2. “Gösterim” kutusundan ısı haritası, pasta ya da çubuk grafik, nokta yoğunluğu, iki değişkenli renk ya da kurallar seçeneğini seç.
3. Açılan ayarları doldur ve “Uygula” düğmesine bas.
- Kurallarda her satır bir koşuldur: `[nüfus] > 10000 and [tür] == "il"`. İlk uyan kural geçerlidir.
- Isı haritası yalnızca gösterimdir. Ölçülebilir bir yüzey için [Raster > Yüzey ve uzaklık > Nokta yoğunluğu] aracını kullan.

## Etiket yazdırma
? haritaya isim yazma; yazılar çok küçük; yazı boyutunu büyütme; yazı rengi; parsel no yaz; etiket; label; yazı ekleme; isimleri göster; ada parsel yazdır
1. Katmana çift tıkla ve “Etiket” sekmesine geç.
2. “Alan” kutusundan yazılacak sütunu seç.
3. İki sütunu birlikte yazmak için ifade yaz: `metin([ada]) + "/" + metin([parsel])`
4. Yazı boyunu ve rengini ayarla, “Uygula” düğmesine bas.
- Yol ve dere adları için “Çizgi boyunca yaz” kutusunu işaretle.

## Katmanı belli ölçekte gösterme ya da gizleme
? yakınlaşınca görünsün; ölçeğe bağlı görünürlük; uzaktan gizle; harita kalabalık
1. Katmana çift tıkla ve “Genel” sekmesine geç.
2. “Bundan uzakta gizle 1:” kutusuna, örneğin 25000 yaz. Harita 1:25.000'den uzaklaşınca katman gizlenir.
3. “Uygula” düğmesine bas. 0 değeri sınır olmadığını gösterir.

## Yalnızca bazı kayıtları gösterme (süzgeç)
? filtre; filtreleme; sadece ankara; koşula göre göster; definition query; gizle; süzme
1. Soldan katmanı seç ve [Katman > Süzgeç] komutunu ver.
2. Alanı, koşulu ve değeri seç ya da ifade yaz: `[nüfus] > 1000 and [il] == "Ankara"`
3. “Uygula” düğmesine bas.
- Süzgeç veriyi silmez. Araçlar ve paylaşım da yalnızca görünen kayıtları kullanır.
- Kaldırmak için süzgeci açıp ifadeyi boşalt.
- Koşula uyanları ayrı katman yapmak için [Analiz > Özniteliğe göre süz] aracını kullan.
> Özniteliğe göre seçme; Konuma göre seçme

## Uydu görüntüsünün ve rasterin görünümü
? görüntü karanlık; kontrast; bant kombinasyonu; renkli gösterim; yakın kızılötesi; raster renkleri; siyah görünüyor
1. Raster katmana çift tıkla.
2. Renkli görüntü için “Üç bant (renkli)” seçeneğini seç ve kırmızı, yeşil, mavi yerine geçecek bantları belirle.
3. Yükseklik gibi tek değerli veri için “Tek bant (renk rampası)” seçeneğini seç.
4. Görüntü karanlık ya da soluksa “Kontrastı yeniden hesapla” düğmesine bas ya da “Uçlardan atılan pay” değerini artır.
- Bitkiyi öne çıkarmak için kırmızı yerine yakın kızılötesi bandı koy.

## İki haritayı kaydırarak karşılaştırma
? swipe; eski yeni karşılaştır; önce sonra; perde; iki görüntü karşılaştır
1. Karşılaştırılacak iki katmanı haritaya ekle.
2. [Harita > Kaydırmalı karşılaştırma] komutunu ver, solda ve sağda duracak katmanları seç.
3. Haritadaki perdeyi sürükle.
4. Kapatmak için aynı komutu yeniden ver.
> İki görüntü arasındaki değişimi bulma

# Tablo, seçim ve hesap

## Öznitelik tablosunu açma ve düzenleme
? tablo; sütunlar; öznitelik; attribute table; kayıtları gör; hücre değiştir; sıralama; bilgi görme
1. Soldan katmanı seç ve [Katman > Öznitelik tablosu] komutunu ver.
2. Sıralamak için sütun başlığına tıkla.
3. Bir değeri değiştirmek için hücreye çift tıkla.
- Tabloda seçtiğin satır haritada da seçilir.
- “Yalnızca seçili satırlar” kutusu tabloyu seçime indirir.
- Tek bir nesnenin bilgisi için {Bilgi} düğmesine basıp nesneye tıkla.
> Alan ekleme ve silme; Alan hesaplama: formülle sütun doldurma

## Alan ekleme ve silme
? sütun ekle; yeni kolon; sütun sil; field ekle; öznitelik ekle
1. Katmanı seç ve [Düzenle > Alan ekle] komutunu ver.
2. Ad ve tür seç: metin, tamsayı, ondalık ya da tarih.
3. Silmek için [Düzenle > Alan sil] komutunu kullan. [Düzenle > Geri al] ile döndürebilirsin.
> Alan hesaplama: formülle sütun doldurma

## Alan hesaplama: formülle sütun doldurma
? sütun hesapla; yolların toplam uzunluğu; uzunluk hesaplama; sütunları topla; formül; field calculator; metrekare hesapla; dönüm hesabı; nüfus yoğunluğu; iki sütunu topla; otomatik doldur; x y koordinat yaz
1. Katmanı seç ve [Düzenle > Alan hesapla] komutunu ver.
2. “Doldurulacak alan” kutusundan sütunu seç.
3. “İfade” kutusuna formülü yaz. Sütun adları köşeli ayraç içinde yazılır.
- Dönüm: `yuvarla(alan() / 1000, 2)`
- Yoğunluk: `[nüfus] / [alan_m2] * 1000000`
- Koşullu: `eğer([nüfus] > 5000, "büyük", "küçük")`
- Koordinat: `x()` ve `y()`
- İşlevler: `alan()`, `uzunluk()`, `x()`, `y()`, `yuvarla(a, 2)`, `büyük(a)`, `küçük(a)`, `metin(a)`, `sayı(a)`, `eğer(koşul, a, b)`, `boşsa(a, b)`
4. “Hesapla” düğmesine bas. Seçim varsa yalnızca seçili satırlar değişir.
> Alan ekleme ve silme; Uzunluk ve alan ölçme

## İki tabloyu birleştirme (ortak sütunla)
? join; excel tablosunu haritaya bağlama; tablo ekleme; excel ile eşleştirme; ortak alan; nüfus verisini illere ekle; vlookup
1. Haritadaki katmanı ve Excel ya da CSV tablonu [Dosya > Veri aç] ile aç.
2. Katmanı seç ve [Düzenle > Tablo birleştir] komutunu ver.
3. Diğer tabloyu ve iki tarafta aynı değeri taşıyan sütunları seç, örneğin il adı ya da plaka kodu.
4. “Birleştir” düğmesine bas. Program kaç kaydın eşleştiğini yazar.
! Eşleşme azsa yazım farkına bak: boşluk, büyük harf ya da sayı ile metin farkı.
> Konuma göre bilgi aktarma

## Özniteliğe göre seçme
? sorgu; koşula göre seç; select by attributes; değeri büyük olanları seç; kayıt bul
1. Katmanı seç ve [Seçim > Özniteliğe göre seç] komutunu ver.
2. Alanı, koşulu ve değeri seç, “Seç” düğmesine bas.
3. [Seçim > Seçime yakınlaş] seçilenleri ekrana getirir.
4. Bitince [Seçim > Seçimi temizle] komutunu ver.
- Fareyle seçmek için {Seç} düğmesini kullan. Shift seçime ekler, Ctrl seçimden çıkarır.
! Seçim varken araçlar yalnızca seçili nesneleri kullanır. Sonuç eksik çıkıyorsa seçimi temizle.
> Yalnızca bazı kayıtları gösterme (süzgeç); Konuma göre seçme

## Konuma göre seçme
? içinde kalan; kesişen; select by location; mahalle içindeki; alan içindeki noktaları seç; dereye yakın binalar; yakınındaki
1. Seçim yapılacak katmanı soldan seç.
2. [Seçim > Konuma göre seç] komutunu ver.
3. İlişkiyi (içinde kalan, kesişen gibi) ve diğer katmanı seç, “Seç” düğmesine bas.
- Dereye 100 metreden yakın binaları bulmak gibi bir soru için önce dereye 100 metrelik tampon oluştur, sonra tamponla kesişen binaları seç.
> Tampon bölge oluşturma; Özniteliğe göre seçme

## Grafik çizme
? histogram; grafik; rapor için grafik; çubuk grafik; saçılım; scatter; pasta; dağılım grafiği; zaman grafiği; chart; istatistik grafiği
1. Katmanı seç ve [İstatistik > Yeni grafik] komutunu ver.
2. Grafik türünü ve alanları seç.
3. Grafikte seçtiğin sütun ya da noktalar haritada da seçilir.
4. “Resim kaydet…” grafiği, “Tabloyu kaydet…” değerleri dosyaya yazar.

# Çizim ve düzenleme

## Yeni katman oluşturma ve çizme
? çizim yapma; arazimin sınırını çizmek; nokta ekle; alan çiz; çizgi çiz; poligon; sayısallaştırma; yeni shp; digitize; parsel çiz
1. [Düzenle > Yeni katman] komutunu ver. Ad ver, türünü seç: alan, çizgi ya da nokta.
2. “Alanlar” kutusuna sütunları yaz: `ad:metin, kat:tamsayı`
3. {Çiz} düğmesine bas ve haritada köşeleri tıkla.
4. Çift tık ya da Enter şekli bitirir. Backspace son noktayı siler, Esc vazgeçer.
5. Bilgilerini öznitelik tablosunda doldur.
- {Yakalama} açıkken çizim yakındaki köşe ve kenarlara tutunur; bitişik parsellerde boşluk kalmaz.
> Ölçüyle çizme: koordinat, kenar ve açı girme; Nesneleri taşıma, bölme, birleştirme ve silme; Akıllı çiz: tıklayınca sınır çizme

## Ölçüyle çizme: koordinat, kenar ve açı girme
? koordinatla çiz; semt; kenar; dik ayak; dik boy; açı ile çizim; yay; cogo; sayıyla çizim; ölçü krokisinden çizme; autocad gibi
1. Düzenlenecek katmanı seç ve {Çiz} düğmesine bas.
2. Düzenleme çubuğunun sağındaki kutuya ölçüyü yaz ve her seferinde Enter'a bas:
- `500100,25 4400200,50` koordinat (önce Y sağa, sonra X yukarı)
- `@12,5 -3` son noktadan farkı
- `25,5<100` kenar ve semt (grad)
- `25,5<+100` kenar ve sağa dönüş açısı; sola dönmek için eksi yaz
- `dik 12 3,5` son kenara göre dik ayak ve dik boy
- `yay` son üç noktadan yay geçirir
3. `kapat` ya da `bitir` yazarak şekli tamamla. `geri` son köşeyi siler.
! Ondalık için virgül kullan, iki sayının arasına boşluk koy.
> Yeni katman oluşturma ve çizme; Nokta listesi (NCN, TXT, CSV) açma

## Köşe düzenleme
? köşe taşı; nokta ekle silme; şekli düzelt; vertex; sınırı düzelt; kırık noktası
1. Katmanı seç ve {Köşe düzenle} düğmesine bas.
2. Nesneye tıkla; köşeleri görünür.
3. Köşeyi sürükleyerek taşı. Kenara çift tıklarsan yeni köşe eklenir, Delete köşeyi siler.
4. Yanlış olursa [Düzenle > Geri al] komutunu ver.

## Nesneleri taşıma, bölme, birleştirme ve silme
? nesne taşı; parsel böl; ikiye ayır; alanları birleştir; merge; split; sil; kes çizgiyle
1. {Seç} düğmesiyle nesneyi seç.
2. Yapmak istediğin işe göre:
- **Taşımak için** {Taşı} düğmesine bas ve seçili nesneyi sürükle.
- **Bölmek için** {Böl} düğmesine bas, nesneyi boydan boya geçen bir çizgi çiz ve çift tıkla.
- **Birleştirmek için** en az iki nesne seçip [Düzenle > Seçilenleri birleştir] komutunu ver. İlk nesnenin bilgileri kalır.
- **Silmek için** [Düzenle > Seçilenleri sil] komutunu ver.
3. Vazgeçersen [Düzenle > Geri al].
> Parsel ayırma (ifraz) ve birleştirme (tevhid)

## Akıllı çiz: tıklayınca sınır çizme
? otomatik çizim; binayı otomatik çiz; sam; tarla sınırını tıklayarak; yapay zeka çizim; akıllı seçim; görüntüden çizim
1. Bilgisayarındaki bir hava, drone ya da uydu görüntüsünü aç. Çevrimiçi altlıkta çalışmaz.
2. {Akıllı çiz} düğmesine bas. İlk seferde model indirilir.
3. Nesnenin içine tıkla. Sınır yanlışsa eksik yere bir daha tıkla, fazla yere sağ tıkla.
4. S tuşu daha büyük ya da küçük nesneyi seçer. Enter nesneyi katmana ekler, Esc vazgeçer.
> Görüntüden bina, ağaç ve araç bulma; Yeni katman oluşturma ve çizme

## Yanlış işlemi geri alma
? geri al; undo; ctrl z; yanlışlıkla sildim; vazgeç; iptal; eski haline döndür; yinele; redo
1. [Düzenle > Geri al] komutunu ver ya da Ctrl+Z'ye bas. Her basış bir düzenlemeyi geri alır.
2. Fazla geri aldıysan [Düzenle > Yinele] komutunu ver.
- Analiz araçları verini değiştirmez, yeni katman üretir. İstemediğin sonucu [Katman > Kaldır] ile listeden çıkar; dosyan silinmez.
- Kaynağa yazılmış bir değişiklik için dosyanın yanındaki tarihli yedeği kullan.

## Çizimi yakındaki köşeye tutturma (yakalama)
? snap; yakalama; köşeye yapıştır; sınırları birbirine yapıştır; tam üstüne çizme; bitişik çizme; kenara tutunma
1. {Yakalama} düğmesini aç.
2. Çizerken ya da köşe taşırken imleci var olan bir köşeye ya da kenara yaklaştır; nokta oraya oturur.
- Çizilmiş katmanlardaki küçük boşluk ve örtüşmeler için topoloji denetimini kullan.
> Topoloji: örtüşme ve boşluk bulma; Yeni katman oluşturma ve çizme

## Düzenlemeleri kaynak dosyaya yazma
? shp değişikliği kaydet; değişiklikler nereye gidiyor; orijinal dosyayı güncelle; edit kaydet; kaynağa kaydet; düzenleme kaybolur mu
Projeyi kaydetmek kaynak dosyanı değiştirmez. Shapefile'ı, `.gdb`'yi ya da GeoPackage'ı güncellemek istersen:
1. Katmanı seç ve [Katman > Değişiklikleri kaynağa kaydet] komutunu ver.
2. Sorulan soruyu onayla.
- Önce dosyanın tarihli bir yedeği alınır, sonra yazılan veri denetlenir.
! Eğri ya da M değeri içeren ve ArcGIS topolojisine bağlı katmanlarda şekil değişikliği kaynağa yazılmaz. Bunlar için [Katman > Dışa aktar] kullan.
> Projeyi kaydetme ve geri açma

## Topoloji: örtüşme ve boşluk bulma
? örtüşen parseller; boşluk; gap; overlap; çakışan alanlar; geometri hatası; topoloji düzelt; binişme
1. [Düzenle > Topoloji denetimi] komutunu ver.
2. Katmanı ve kuralları seç, “Denetle” düğmesine bas.
3. Hatalar yeni bir katman olarak eklenir. Tabloda seçip yakınlaşarak bak.
4. Kendiliğinden düzeltmek için hata katmanını seç ve [Düzenle > Topoloji hatalarını düzelt] komutunu ver.
5. Sonra yeniden denetle.
> Veri kalitesini denetleme

## Değer listesi ve ilişki tanımlama
? domain; açılır liste; kodlu değer; relationship; alt tür; ilişkili tablo; veri girişini sınırlama
1. `.gdb` ya da GeoPackage içindeki bir katmanı seç.
2. [Düzenle > Değer listeleri] komutunu ver. Her satıra bir kod yaz: `1 = Beton`
3. “Alanlara bağla” sekmesinde listeyi kullanacak alanı seç.
4. Kurala uymayan kayıtlar için [Düzenle > Kurallara uymayanları seç].
- Tabloları bağlamak için [Düzenle > İlişkiler], bağlı kayıtları bulmak için [Düzenle > İlişkili kayıtları seç].

## Veri kalitesini denetleme
? veri kontrol; çift kayıt; aynı kayıt iki kere; hatalı kayıt; boş alan; yinelenen; mükerrer; data reviewer; kalite raporu
1. [Paylaş > Veri kalitesi] penceresini aç.
2. “Kural ekle…” ile kural koy: boş olmamalı, yinelenmemeli, geometri geçerli olmalı gibi.
3. “Denetle” düğmesine bas. Hatalar haritaya katman olarak gelir.
4. “Raporu kaydet…” ile sonucu web sayfası olarak sakla.
- Kurallar projeyle birlikte saklanır; veri değişince yeniden denetleyebilirsin.

# Analiz

## Tampon bölge oluşturma
? buffer; yolun iki yanına şerit; çevresinde alan; 100 metre çevre; koruma bandı; yol kenarı; etki alanı; mesafe alanı
1. [Analiz > Tampon bölge] aracını aç.
2. Katmanı seç ve “Uzaklık (m)” kutusuna metre olarak uzaklığı yaz.
3. Üst üste binen tamponların tek alan olmasını istiyorsan “Sonuçları birleştir” kutusunu işaretle.
4. “Çalıştır” düğmesine bas.
> Konuma göre seçme; Kesme, kesişim, fark ve birleşim

## Kesme, kesişim, fark ve birleşim
? clip; intersect; union; erase; il sınırına göre kes; ortak alan; çakıştırma; overlay; dışında kalan
Hangisini seçeceğine sonuçta ne istediğine göre karar ver:
- **Sınırın içinde kalan parça:** [Analiz > Kes]
- **İki katmanın ortak yeri, ikisinin de bilgisiyle:** [Analiz > Kesişim]
- **Diğer katmanın dışında kalan:** [Analiz > Fark]
- **İkisinin bütün parçaları:** [Analiz > Birleşim]
1. Aracı aç, “Katman” kutusunda işlenecek katmanı, “Diğer katman” kutusunda sınırı seç.
2. “Çalıştır” düğmesine bas. Sonuç yeni katmandır, veri değişmez.
- Görüntüyü ya da yükseklik verisini kesmek için [Raster > Dönüştür > Rasteri kes].
> İlçelerden il yapma (kaynaştırma); Alan hesaplama: formülle sütun doldurma

## İlçelerden il yapma (kaynaştırma)
? dissolve; birden çok dosyayı tek katmanda topla; aynı değerdekileri birleştir; sınırları kaldır; mahalleleri birleştir; gruplama
1. [Analiz > Kaynaştır] aracını aç.
2. Katmanı ve “Gruplama alanı” kutusunda ortak değeri seç, örneğin il adı.
3. “Çalıştır” düğmesine bas. Aynı değeri taşıyan komşular tek nesne olur.
- İki ayrı katmanın kayıtlarını tek katmanda toplamak için [Analiz > Katmanları birleştir].

## Konuma göre bilgi aktarma
? spatial join; hangi mahallede; noktaya ilçe adını yaz; içinde bulunduğu; konumla birleştir; hangi parselde
1. [Analiz > Konuma göre birleştir] aracını aç.
2. “Katman” kutusunda bilgi eklenecek katmanı (örneğin noktalar), “Diğer katman” kutusunda bilginin alınacağı katmanı (örneğin mahalleler) seç.
3. “Çalıştır” düğmesine bas. Yeni katmanda her noktanın yanında mahallesinin bilgileri olur.
- Tersi için, yani her mahallede kaç nokta olduğunu saymak için [Ağ ve konum > Bölge ve pazar > Alana göre özetle].
> Her alandaki nesneleri sayma

## Her alandaki nesneleri sayma
? kaç bina var; ilçe başına sayım; mahallede kaç okul; toplamını al; içindekileri say; summarize within; özet tablo
1. [Ağ ve konum > Bölge ve pazar > Alana göre özetle] aracını aç.
2. “Alanlar” kutusunda mahalle gibi alanları, “Özetlenecek katman” kutusunda sayılacak nesneleri seç.
3. Toplam ya da ortalama istiyorsan “Değer” alanını seç.
4. “Çalıştır” düğmesine bas.
- Raster değerlerinin alan başına ortalaması için [Raster > Hesap > Bölge istatistiği].

## Aynı işlemi çok dosyada çalıştırma
? toplu işlem; batch; hepsine uygula; her dosya için; seri işlem; otomatik tekrar
1. [Analiz > Araç kutusu] penceresini aç ve aracı ara.
2. Araca sağ tıkla ve “Toplu çalıştır…” seçeneğini seç.
3. Katmanları işaretle ya da “Dosya ekle…” ile dosyaları seç, çıktı klasörünü göster.
4. “Çalıştır” düğmesine bas.
> Model kurma: işlemleri zincirleme

## Model kurma: işlemleri zincirleme
? model builder; iş zinciri; otomasyon; döngü; koşul; her il için tekrar; arka arkaya araç
1. [Analiz > Yeni model] penceresini aç.
2. “Girdi ekle” ile katman, “Araç ekle” ile işlem kutusu koy.
3. Bir kutunun sağındaki noktayı diğer kutuya sürükleyerek bağla.
4. Tekrar için girdiye çift tıkla ve “Model yeniden çalışsın” seçeneğini ayarla: her nesne, her değer ya da klasördeki her dosya.
5. Koşul için aracı seçip “Koşul” düğmesine bas.
6. “Çalıştır” düğmesine bas. “Kaydet” modeli dosyaya yazar.
- Daha önce yaptığın işlemlerden model çıkarmak için [Analiz > İşlem geçmişi] penceresinde “Seçilenlerden model oluştur”.

## Python ile çalışma
? python; betik; script; kod; arcpy; programlama; zamanlanmış görev; eklenti; plugin
1. [Analiz > Python penceresi] komutunu ver.
2. `pafta.yardim()` yaz ve Ctrl+Enter'a bas. Kullanabileceğin işlevler listelenir.
3. Bir aracı kodla çalıştırmak için `pafta.calistir("buffer", …)` biçimini kullan. Her aracın kod adı bu kılavuzdaki araç sayfasında yazar.
- Betik pencere açmadan da çalışır: `Pafta.exe --betik is.py`
- Araç kutusuna kendi aracını eklemek için [Analiz > Eklentiler].
! Yalnızca güvendiğin betik ve eklentileri çalıştır; dosyalarına erişebilirler.

# Arazi ve su

## Yükseklik verisi indirme
? dem indir; srtm; sayısal yükseklik modeli; dtm; yükseklik verisi nereden; copernicus; rakım
1. Çalışma alanını gösteren bir alan katmanı aç ya da çiz.
2. [Raster > Arazi > Yükseklik verisi indir] aracını aç ve alanı seç.
3. Çıktı dosyasını seçip “Çalıştır” düğmesine bas. Veri Copernicus'un 30 metrelik dünya modelidir.
! Bu veride ağaç ve bina yüksekliği de vardır. Proje ölçüsünde iş için kendi ölçümünü ya da LiDAR verisini kullan.
> Eğim, bakı ve kabartma haritası; Eş yükselti eğrisi çıkarma

## Eğim, bakı ve kabartma haritası
? eğim haritası; slope; bakı; aspect; hillshade; gölgelendirme; yamaç; arazi eğimi; güneye bakan
1. Yükseklik rasterini aç. Yoksa önce indir.
2. İstediğin aracı çalıştır:
- [Raster > Arazi > Eğim]: derece ya da yüzde olarak eğim
- [Raster > Arazi > Bakı]: yamacın baktığı yön; 0 kuzey, 90 doğu, 180 güney, 270 batı
- [Raster > Arazi > Gölgeli kabartma]: haritanın altına konan gölgeli görünüm
3. Eğimi sınıflara ayırmak için [Raster > Hesap > Yeniden sınıflandır] aracına kural yaz: `0 - 10 = 1`
! Yükseklik verisi enlem ve boylam sistemindeyse önce metre kullanan bir sisteme dönüştür.
> Yükseklik verisi indirme; Uygun yer seçimi

## Eş yükselti eğrisi çıkarma
? kontur; tesviye eğrisi; izohips; münhani; contour; eşyükselti; topoğrafik harita
1. Yükseklik rasterini aç.
2. [Raster > Arazi > Eş yükselti eğrileri] aracını aç.
3. “Aralık” kutusuna eğriler arasındaki yükseklik farkını yaz, örneğin 10.
4. Eğriler çok kırıklıysa “Yumuşatma (hücre)” değerini artır.
5. “Çalıştır” düğmesine bas. Her beşinci eğri `ana_eğri` alanında işaretlenir; bunu kalın çizgi ve etiket için kullan.
> Noktalardan yüzey oluşturma; Etiket yazdırma

## Noktalardan yüzey oluşturma
? enterpolasyon; idw; kot noktalarından arazi; interpolasyon; tin; ölçüm noktasından harita; yağış haritası; kriging
Elindeki veriye göre seç:
- **Arazi kot noktaları:** [3B > Yüzey > TIN'den yükseklik rasteri]. Dere ve şev gibi kırık hatları da verebilirsin.
- **Genel amaç, hızlı:** [Raster > Yüzey ve uzaklık > Noktalardan yüzey (enterpolasyon)]
- **Yağış, kirlilik gibi ölçümler ve hata payı gerekiyorsa:** [İstatistik > Kriging > Kriging]
1. Aracı aç, nokta katmanını ve değer alanını seç.
2. Hücre boyutunu yaz. Noktalar arası uzaklığın yarısından büyük olmasın.
3. “Çalıştır” düğmesine bas.
> Kriging ile tahmin haritası; Eş yükselti eğrisi çıkarma

## Kazı ve dolgu hacmi hesaplama
? hafriyat; kübaj; hacim; kazı dolgu; tesviye; cut fill; toprak hesabı; baraj hacmi
1. Mevcut yüzeyin yükseklik rasterini aç.
2. [3B > Yüzey > Kazı ve dolgu hacmi] aracını aç.
3. Tasarım yüzeyi rasterin varsa onu seç; düz bir kota indirilecekse “Sabit kot (m)” kutusuna kotu yaz.
4. Hesabı parsel gibi alanlara ayırmak için “Hesap alanları” kutusunu doldur.
5. “Çalıştır” düğmesine bas. Artı değer dolgu, eksi değer kazıdır.

## Kesit (profil) çıkarma
? profil; en kesit; boy kesit; yükseklik grafiği; yol profili; arazi kesiti
1. Yükseklik rasterini aç.
2. [3B > Haritada kesit çiz] komutunu ver, hattı tıklayarak çiz ve çift tıkla.
3. Açılan pencerede uzunluğu, en alçak ve en yüksek yeri, eğimi gör.
4. Resmi ya da tabloyu kaydet.
- Elinde yol gibi hazır bir çizgi varsa onu seçip [3B > Çizgi katmanının kesiti] komutunu ver.

## Havza ve akarsu ağı çıkarma
? su toplama havzası; dereleri otomatik çıkar; dere çıkar; watershed; drenaj; akarsu; hidroloji; havza sınırı; stream
1. Yükseklik rasterini aç. Çukurlar kendiliğinden doldurulur.
2. Dereler için [Raster > Hidroloji > Akarsu ağı] aracını çalıştır. “En az birikim (hücre)” küçüldükçe daha çok dere çıkar.
3. Havza için dereden suyun çıktığı yere bir nokta koy.
4. [Raster > Hidroloji > Su toplama havzası] aracında bu noktayı seç. “Akarsuya yakalama (hücre)” noktayı en yakın dereye oturtur.
- Bütün alanı küçük havzalara bölmek için [Arazi ve afet > Arazi biçimi > Alt havzalar].
> Su baskını ve taşkın haritası

## Su baskını ve taşkın haritası
? taşkın; sel; sel riski; su altında kalan evler; deniz yükselmesi; baraj gölü; su altında kalacak; flood; dere taşması; su seviyesi
1. Yükseklik rasterini aç.
2. Deniz, göl ya da baraj için [Arazi ve afet > Su baskını > Su baskını hazırla (deniz, göl, baraj)], dere için [Arazi ve afet > Su baskını > Dere taşkını hazırla (HAND)] aracını çalıştır.
3. [Arazi ve afet > Su düzeyi çubuğu] komutunu ver ve kotu kaydır. Alan, hacim ve etkilenen nesneler anında değişir.
4. “Su alanını katman yap” ile o andaki su yüzeyini sakla.
5. Kot, alan ve hacim tablosu için [Arazi ve afet > Su baskını > Su düzeyi çizelgesi].
! Hesap durgun su içindir; akış hızı ve süre yoktur. Resmî taşkın haritasının yerine geçmez.
> Radar görüntüsünden su ve taşkın alanı; Havza ve akarsu ağı çıkarma

## Erozyon ve heyelan haritası
? rusle; toprak kaybı; heyelan duyarlılık; landslide; erozyon riski; ls faktörü
**Erozyon:**
1. [Arazi ve afet > Arazi biçimi > Islaklık, akarsu gücü ve LS] ile LS rasterini üret.
2. [Arazi ve afet > Erozyon ve heyelan > Toprak kaybı (RUSLE)] aracında LS rasterini seç, bölgenin R ve K değerlerini yaz. Bitki örtüsü için NDVI rasteri verebilirsin.
**Heyelan:**
1. Eğim, bakı ve jeoloji gibi etken rasterlerini ve bilinen heyelanların katmanını aç.
2. [Arazi ve afet > Erozyon ve heyelan > Heyelan duyarlılığı] aracını çalıştır.
! İkisi de tarama amaçlıdır; zemin etüdü ve resmî çalışma yerine geçmez.

## Yükseklik modelini elle düzeltme
? dem düzelt; hatalı kot; köprü silme; yüzey düzleme; çukur kapatma; yükseklik değiştir
1. Yükseklik rasterini seç ve [Arazi ve afet > Yükseklik modelini elle düzelt] komutunu ver.
2. “Düzeltmeye başla…” ile kopyanın yerini seç. Özgün dosya değişmez.
3. Yapılacak işi seç, “Haritada alan çiz” düğmesine bas ve alanı çiz.
4. Yanlışsa “Geri al” düğmesine bas.

## Görünürlük ve güneşlenme
? viewshed; nereden görünür; baz istasyonu; görüş; gölge; güneş alan; güneş paneli; line of sight
- **Nereler görünür:** [3B > Görünürlük > Görünür alan]. Gözlemci noktalarını ve göz yüksekliğini ver.
- **İki nokta birbirini görüyor mu:** [3B > Görünürlük > Görüş hattı]
- **Bir günde kaç saat güneş alır:** [3B > Görünürlük > Güneşlenme]
1. Yükseklik rasterini aç; binaları da hesaba katmak için LiDAR'dan üretilmiş yüzey modeli kullan.
2. Aracı aç, kutuları doldur ve “Çalıştır” düğmesine bas.

## Uygun yer seçimi
? yer seçimi analizi; suitability; çok ölçütlü; ağırlıklı çakıştırma; uygunluk haritası; weighted overlay; nereye yapılmalı
Birkaç ölçütü puana çevirip toplayarak en uygun yerleri bulursun.
1. Her ölçüt için bir raster hazırla: eğim, yola uzaklık ([Raster > Yüzey ve uzaklık > Uzaklık yüzeyi]) gibi.
2. Her birini [Raster > Hesap > Yeniden sınıflandır] ile aynı puan aralığına çevir. Örnek: `0 - 5 = 10`, `5 - 15 = 5`, `15 - * = 0`
3. [Raster > Hesap > Raster hesaplayıcı] ile ağırlıklı topla: `[eğim_puan] * 0.6 + [yol_puan] * 0.4`
4. En yüksek puanlı yerleri [Raster > Dönüştür > Rasterden alana] ile alana çevir.
! Rasterlerin aynı koordinat sisteminde ve aynı hücre boyutunda olmasına dikkat et.
> Eğim, bakı ve kabartma haritası; Tesis yeri seçimi (yol ağıyla)

# Uydu, drone ve radar

## Uydu görüntüsü bulma ve indirme
? sentinel indir; ücretsiz uydu görüntüsü; güncel görüntü; bulutsuz; landsat; uydu fotoğrafı; copernicus görüntü
1. Haritayı ilgilendiğin yere getir ya da bir alan katmanı aç.
2. [Görüntü > Uydu görüntüsü bul] penceresini aç.
3. Alanı, tarih aralığını ve kabul ettiğin en çok bulut oranını seç, “Ara” düğmesine bas.
4. Listeden bir güne tıklayıp önizlemesine bak.
5. “Seçili günü indir” düğmesine bas. Yalnızca seçtiğin alan iner.
- Her gün bulutluysa Ctrl ile birkaç gün seç ve “Seçili günlerden bulutsuz görüntü yap” düğmesine bas.
- Görüntü Sentinel-2'dir: hücre 10 metre, üyelik ve ücret yok. Tek tek araba ya da küçük bina görünmez.
> NDVI ve bitki sağlığı haritası; İki görüntü arasındaki değişimi bulma; Tarlanın yıl içindeki gelişim grafiği

## NDVI ve bitki sağlığı haritası
? bitki indeksi; ndvi hesapla; bitki sağlığı; yeşillik; ndwi; su indeksi; savi; evi; tarım; kuraklık
1. Kırmızı ve yakın kızılötesi bandı olan bir görüntü aç.
2. [Görüntü > Bantlar > Bant indeksi (NDVI ve diğerleri)] aracını aç.
3. İndeksi seç ve bant numaralarını yaz. Dört bantlı Sentinel-2 dosyasında genellikle mavi 1, yeşil 2, kırmızı 3, yakın kızılötesi 4'tür.
4. “Çalıştır” düğmesine bas.
- NDVI -1 ile 1 arasındadır. Yoğun sağlıklı bitki 0,6'nın üstünde, çıplak toprak 0,2'nin altında, su eksidedir.
> Tarlanın yıl içindeki gelişim grafiği; Uydu görüntüsü bulma ve indirme

## Tarlanın yıl içindeki gelişim grafiği
? zaman serisi; ürün gelişimi; hasat zamanı; tarla izleme; ndvi grafiği; ekin takibi
1. Tarlaların katmanını aç ya da tarlaları çiz (en çok 50).
2. [Görüntü > Uydu arşivi > İndeks zaman grafiği (Sentinel-2)] aracını aç.
3. Tarlaları, indeksi ve tarih aralığını seç, “Çalıştır” düğmesine bas.
4. Grafik kendiliğinden açılır. “düzgün” sütunu bulut artıklarından arındırılmış eğridir.
> Tarla sınırlarını kendiliğinden çıkarma

## Tarla sınırlarını kendiliğinden çıkarma
? tarla sınırı; parsel otomatik; tarım alanı; field boundary; ekili alan bul
1. Çalışma alanını gösteren bir alan katmanı aç ya da çiz.
2. [Görüntü > Uydu arşivi > Hazır model: tarla sınırlarını çıkar] aracını aç.
3. Alanı ve yılı seç, “Çalıştır” düğmesine bas. Görüntüleri program kendisi indirir.
! Çıkan sınırlar ekim sınırıdır; kadastro sınırı değildir.

## Görüntüden bina, ağaç ve araç bulma
? otomatik bina çıkarma; ağaç sayma; araba sayma; yapay zeka; nesne tespiti; object detection; hazır model; zeytin ağacı
1. Bilgisayarındaki hava, drone ya da ayrıntılı uydu görüntüsünü aç.
2. [Görüntü > Hazır model kütüphanesi] penceresinden gereken modeli indir. Bir kez iner, sonra internetsiz çalışır.
3. Aracı aç, görüntüyü seç ve “Çalıştır” düğmesine bas:
- [Görüntü > Derin öğrenme > Hazır model: bina bul]: 30-50 cm hücre en iyisidir
- [Görüntü > Derin öğrenme > Hazır model: ağaç bul]: 10 cm dolayında hücre
- [Görüntü > Derin öğrenme > Hazır model: araç bul]: 15 cm ya da daha ince hücre
- [Görüntü > Derin öğrenme > Hazır model: arazi örtüsü]: bina, yol, su, orman gibi 15 sınıf
- [Görüntü > Derin öğrenme > Hazır model: yazıyla bul]: “tekne”, “tenis kortu” gibi yazdığın nesne
4. Az nesne bulunuyorsa “En az güven” değerini düşür; yanlış çoksa yükselt.
! Sonuçları gözden geçir. Sentinel-2 gibi 10 metrelik görüntüde bu modeller çalışmaz.
> Kendi yapay zekâ modelini eğitme; İki tarih arasında bina değişimi; Akıllı çiz: tıklayınca sınır çizme

## Kendi yapay zekâ modelini eğitme
? model eğit; derin öğrenme; training; örnek toplama; deep learning; etiketleme; yolo; kendi nesnem
1. Görüntüyü aç ve [Görüntü > Örnek alanlar] panelini aç.
2. “Sınıf ekle…” ile bulunacak şeyi yaz, “Örnek çiz” düğmesine bas ve örneklerin çevresini tek tek çiz. En az birkaç yüz örnek iyi olur.
3. [Görüntü > Derin öğrenme modeli eğit] komutunu ver. Tek tek nesne mi, her pikselin sınıfı mı öğrenileceğini seç.
4. Eğitim bitince başarı yüzdesini gör.
5. Modeli başka görüntüde çalıştırmak için [Görüntü > Derin öğrenme > Nesne algıla] ya da [Görüntü > Derin öğrenme > Piksel sınıflandır].
- Ağaç için hazır modeli kendi örneklerinle geliştirebilirsin: [Görüntü > Hazır model kütüphanesi] penceresinde “Örneklerimle eğit…”.
! Örnek çizdiğin alanda hiçbir nesneyi atlama; atlanan nesne modele yanlış öğretir.
> Arazi örtüsünü sınıflandırma; Görüntüden bina, ağaç ve araç bulma

## Arazi örtüsünü sınıflandırma
? sınıflandırma; supervised classification; eğitimli; kontrollü; random forest; svm; arazi kullanımı; land cover; kappa; doğruluk
1. Görüntüyü aç ve [Görüntü > Örnek alanlar] panelinde her sınıf için (su, orman, tarla, yapı) birkaç örnek alan çiz.
2. [Görüntü > Sınıflandır > Örnek alanları incele] ile sınıfların karışıp karışmadığına bak.
3. [Görüntü > Sınıflandır > Eğitimli sınıflandır] aracını çalıştır. Kararsızsan rastgele orman yöntemini seç.
4. Tek tük pikselleri [Görüntü > Sınıflı raster > Sınıflı rasteri temizle] ile temizle.
5. Doğruluk için [Görüntü > Sınıflandır > Denetim noktası üret], noktaların gerçek sınıfını doldur, sonra [Görüntü > Sınıflandır > Doğruluk değerlendir].
6. Hektar olarak sonuç için [Görüntü > Sınıflı raster > Sınıf alanları].
- Örnek çizmek istemiyorsan [Görüntü > Sınıflandır > Eğitimsiz sınıflandır] benzer pikselleri kendisi gruplar.
! Doğruluğu, eğitimde kullandığın örneklerle ölçme.

## İki görüntü arasındaki değişimi bulma
? değişim analizi; change detection; orman kaybı; yapılaşma; eski yeni görüntü farkı; yangın alanı
1. Aynı yerin iki tarihli görüntüsünü aç. Aynı mevsimden seçersen sonuç daha doğru olur.
2. [Görüntü > Değişim > Gelişmiş değişim algılama] aracını aç, önceki ve sonraki görüntüyü seç, “Çalıştır” düğmesine bas.
3. Sonuca bakarken [Harita > Kaydırmalı karşılaştırma] ile iki görüntüyü üst üste kontrol et.
- Neyin neye dönüştüğünü öğrenmek için iki tarihi ayrı ayrı sınıflandır, sonra [Görüntü > Sınıflı raster > Sınıf değişimi].
- Dört ya da daha çok tarihte sürekli artış ya da azalış için [Görüntü > Değişim > Zaman serisi eğilimi].
> İki tarih arasında bina değişimi

## İki tarih arasında bina değişimi
? yeni yapılan binalar; yıkılan bina; kaçak yapı; deprem hasarı; yıkım; inşaat takibi
1. Aynı yerin iki tarihli, 30-50 cm hücreli görüntüsünü aç.
2. [Görüntü > Derin öğrenme > Hazır model: bina değişimi] aracını aç, önceki ve sonraki görüntüyü seç.
3. Görüntüler farklı açılardan çekildiyse “Görüntüler arasındaki en büyük kayma (m)” değerini artır.
4. “Çalıştır” düğmesine bas. Sonuç yeni, yok olmuş, değişmiş ve denetle diye renklenir.
! “değişmiş” ve “denetle” sonuçlarında yanlış uyarı çoktur, görüntüye bakarak ele. Ayakta duran hasarlı bina gösterilmez.

## Drone fotoğraflarından ortofoto ve yüzey modeli
? drone; iha; ortofoto; fotogrametri; insansız hava aracı; pix4d; metashape; nokta bulutu üretme; dsm
1. [Görüntü > Drone fotoğraflarını işle] penceresini aç.
2. Fotoğrafları ve boş bir sonuç klasörü seç. Fotoğraflarda GPS konumu olmalı ve komşu fotoğraflar en az %60 bindirmeli.
3. Doğru kot ve konum gerekiyorsa yer kontrol noktası dosyasını ver.
4. İstersen “Nokta bulutunu da kaydet (.laz)” ve “Fotoğraf kaplamalı 3B model de üret (.glb ve .obj)” kutularını işaretle.
5. İşlemi başlat. Ortofoto ve yüzey modeli haritaya eklenir.
! Kontrol noktası vermezsen konum ve kot, drone'un GPS'i kadar doğrudur; metrelerce kayabilir.
> 3B sahne açma; Kazı ve dolgu hacmi hesaplama

## Radar görüntüsünden su ve taşkın alanı
? sentinel-1; sar; radar; bulutlu havada taşkın; sel haritası; su alanı uydu
1. İndirdiğin Sentinel-1 GRD zip dosyasını aç, klasördeki `manifest.safe` dosyasını [Görüntü > Radar > Sentinel-1 hazırla] aracında seç.
2. Benekleri [Görüntü > Radar > Benek süz] ile azalt.
3. [Görüntü > Radar > Su ve taşkın alanı] aracını çalıştır.
4. Taşkını bulmak için taşkından önceki görüntüde de aynısını yap ve ikisini karşılaştır.
! Radar gölgesi ve düz asfalt da su gibi görünebilir.
> Su baskını ve taşkın haritası

## Yer çökmesi ve deprem hareketi (InSAR)
? insar; çökme; deformasyon; zemin hareketi; heyelan izleme; obruk; sübsidans; deprem yer değiştirme
Pafta hazır InSAR sonuçlarını açar ve yorumlar; ham radar verisinden hesap yapmaz.
1. ASF HyP3 ya da COMET LiCSAR'dan ürünü indir.
2. [Görüntü > Zemin hareketi > InSAR ürününü aç] aracında zip dosyasını seç. Sonuç santimetredir.
3. Bina ya da mahalle başına özet için [Görüntü > Zemin hareketi > Yerlere göre hareket özeti].
4. Eşiği aşan yerleri çizmek için [Görüntü > Zemin hareketi > Hareketli bölgeleri çiz].
! Hava koşulları birkaç santimetrelik yanlış hareket gösterebilir. Tek sonuca güvenme, birkaç tarihi karşılaştır.

## Landsat ve Sentinel-2 düzeltmesi, yüzey sıcaklığı
? atmosferik düzeltme; yansıma; yüzey sıcaklığı; ısı adası; termal; mtl; toa boa; dos
1. İndirdiğin sahnenin sıkıştırılmış dosyasını aç.
2. [Görüntü > Uydu hazırlama > Atmosferik düzeltme (Landsat, Sentinel-2)] aracında metaveri dosyasını seç (Landsat'ta adı MTL ile biter, Sentinel-2'de MTD ile başlar).
3. Landsat'tan sıcaklık haritası için [Görüntü > Uydu hazırlama > Yüzey sıcaklığı (Landsat)].
- Pafta'nın uydu penceresinden indirilen görüntüler zaten düzeltilmiştir.

## Mineral ve malzeme tanıma (hiperspektral)
? hiperspektral; tayf kitaplığı; maden; mineral haritası; spektral; envi; kil; kitaplık
1. Çok sayıda bandı ve dalga boyu bilgisi olan, atmosferi düzeltilmiş bir görüntü aç.
2. [Görüntü > Hiperspektral > Tayf kitaplığıyla malzeme haritası] aracını çalıştır.
3. Belirli bir yeri tanımak için alan çiz ve [Görüntü > Hiperspektral > Örnek alanı kitaplıkta tanı].
! Sentinel-2 ve Landsat'ın bant sayısı buna yetmez. Sonuç adaydır; arazide doğrulanmalıdır.

# Yol ağı ve adres

## Rota çizme
? en kısa yol; navigasyon; yol tarifi; iki nokta arası yol; en hızlı güzergâh; rota bul
1. Bir yol katmanı aç. Yoksa [Dosya > OpenStreetMap verisi indir] ile yolları indir.
2. [Ağ ve konum > Haritada rota çiz] komutunu ver.
3. Sağdaki panelde yol katmanını ve ölçütü (süre ya da mesafe) seç.
4. Haritada durakları sırayla tıkla. Rota ve tarifi panelde çıkar.
5. “Katman yap” rotayı katman olarak saklar.
- Çok durak varsa sırayı programın bulması için paneldeki “Sıra” ayarını değiştir.
! Trafik ve dönüş yasakları hesaba katılmaz.
> Hizmet alanı: 10 dakikada ulaşılan yerler; Yol ağı çalışmıyor: ağı denetleme

## Hizmet alanı: 10 dakikada ulaşılan yerler
? isochrone; en uzak mahalleler; hastaneye uzaklık; ulaşım süresi; itfaiye 5 dakika; erişim alanı; service area; kaç dakikada gidilir; yürüme mesafesi
1. Yol katmanını ve tesislerin nokta katmanını aç.
2. [Ağ ve konum > Ağ > Hizmet alanı] aracını aç.
3. “Sınırlar (dakika ya da m)” kutusuna değerleri noktalı virgülle yaz: `5; 10; 15`
4. Ölçütü ve hız alanını seç, “Çalıştır” düğmesine bas.
- Her olaya en yakın tesisi bulmak için [Ağ ve konum > Ağ > En yakın tesis].

## Tesis yeri seçimi (yol ağıyla)
? nereye şube açmalı; location allocation; en uygun yer; okul yeri; itfaiye nereye; depo yeri; pazar payı
1. Talep noktalarını (nüfus gibi), aday yerleri ve yol katmanını aç.
2. [Ağ ve konum > Ağ > Tesis yeri seç] aracını aç.
3. Amacı ve seçilecek tesis sayısını yaz, “Çalıştır” düğmesine bas.
- Müşterilerin hangi mağazaya gideceğini tahmin etmek için [Ağ ve konum > Bölge ve pazar > Pazar payı (Huff)].

## Araçlara dağıtım rotası planlama
? kargo dağıtımı; çok durak; filo; çöp toplama; servis güzergahı; vehicle routing; araç rotalama; sipariş
1. Depo noktasını, siparişleri ve yol katmanını aç.
2. [Ağ ve konum > Ağ > Araç rotalarını planla] aracını aç.
3. Araç sayısını, kapasiteyi ve varsa yük alanını gir. 0 değeri sınır olmadığını gösterir.
4. “Çalıştır” düğmesine bas.
! Tek depo desteklenir; müşteri saat aralığı hesaba katılmaz.

## Yol ağı çalışmıyor: ağı denetleme
? rota bulunamadı; kopuk yol; yollar bağlı değil; ağ hatası; yol ağı oluşturma
1. [Ağ ve konum > Ağ > Ağı denetle] aracını çalıştır. Kopuk parçaları ve birbirine değmeyen uçları gösterir.
2. Çizgiler ortak köşe olmadan kesişiyorsa “Yollar nerede bağlanır” ayarında her kesişmeyi kavşak say.
3. Yakın ama değmeyen uçları {Köşe düzenle} ve {Yakalama} ile birleştir.

## Adresleri haritaya işleme
? geocoding; adres eşleme; excel adres listesi; adresi koordinata çevir; müşteri adresleri; kapı numarası; adresten nokta
1. Adres listesini (Excel ya da CSV) [Dosya > Veri aç] ile aç.
2. Kendi adres noktaların ya da numaralı yolların varsa [Ağ ve konum > Adres > Adres eşle] aracını kullan. Adresler bilgisayarından çıkmaz.
3. Yoksa [Ağ ve konum > Adres > Adres ara (çevrimiçi)] aracını kullan; tek seferde en fazla 200 adres.
- Tersi için, yani noktanın adresini yazmak için [Ağ ve konum > Adres > Noktanın adresini bul].
! Çevrimiçi aramada adresler sunucuya gönderilir. Kişisel ya da gizli adreslerde kullanma.

## Dengeli satış ya da hizmet bölgesi oluşturma
? bölge tasarımı; satış bölgesi; eşit nüfuslu bölge; territory; seçim bölgesi; thiessen; voronoi; en yakın merkez
1. Mahalle gibi küçük alanların katmanını aç.
2. [Ağ ve konum > Bölge ve pazar > Bölge tasarla] aracını aç.
3. Dengelenecek değeri (nüfus, müşteri sayısı) ve bölge sayısını seç, “Çalıştır” düğmesine bas.
- Her yeri en yakın merkeze vermek için [Ağ ve konum > Bölge ve pazar > En yakın merkez alanları (Thiessen)].

# 3B ve LiDAR

## 3B sahne açma
? üç boyutlu; 3d; binaları yükselt; 3 boyutlu görünüm; arazi 3b; perspektif; uçuş videosu; gölge
1. Haritada göstermek istediğin yere yaklaş. Yükseklik rasteri açıksa arazi kabarık görünür.
2. [3B > 3B sahne] komutunu ver.
3. Binaları yükseltmek için sağdaki listede bina katmanının yanında yükseklik ya da kat alanını seç.
4. Harita görünümü değişirse “Sahneyi yenile” düğmesine bas.
- “Düşey abartı” düz araziyi belirginleştirir.
- “Gölgeleri göster” kutusu ve tarih ile saat, güneşin gerçek yerine göre gölge verir.
- “Kare ekle” ve “Oynat” ile uçuş hazırla, “Videoya kaydet…” ile kaydet.
! Sahne, OpenGL 3.2 destekleyen bir ekran kartı ister.
> 3B kent ve yapı modeli açma (CityGML, IFC); Drone fotoğraflarından ortofoto ve yüzey modeli

## 3B kent ve yapı modeli açma (CityGML, IFC)
? bim; ifc; citygml; revit; cityjson; 3d tiles; kent modeli; yapı modeli; dijital ikiz
1. [Dosya > Veri aç] ile `.gml`, `.city.json`, `.ifc`, `tileset.json` ya da `.glb` dosyasını seç.
2. [3B > 3B sahne] komutuyla modele bak.
3. IFC dosyası yanlış yerde çıkarsa [3B > Kent modeli > IFC modelini yerine oturt] aracında sıfır noktasının koordinatını yaz.
- Kendi binalarını 3B dosya olarak vermek için [3B > Kent modeli > Binaları CityJSON olarak yaz].
! Revit (`.rvt`) dosyası doğrudan açılmaz; Revit'ten IFC olarak dışa aktar.

## LiDAR nokta bulutundan arazi modeli
? las; laz; lidar; nokta bulutu; zemin ayırma; point cloud; sayısal arazi modeli; dtm dsm
1. [Dosya > Veri aç] ile `.las` ya da `.laz` dosyasını aç.
2. [3B > LiDAR > Nokta bulutu özeti] ile zemin sınıfının (2) olup olmadığına bak.
3. Zemin ayrılmamışsa [3B > LiDAR > Zemini sınıfla] aracını ya da uçak verisinde [3B > LiDAR > Hazır model: nokta bulutunu sınıfla] aracını çalıştır.
4. Çıplak arazi için [3B > LiDAR > Arazi modeli (zemin)], bina ve ağaç dahil yüzey için [3B > LiDAR > Yüzey modeli (bina ve ağaç dahil)].
5. Bina ve ağaç yüksekliği için [3B > LiDAR > Zeminden yükseklik modeli].
- Yanlış sınıflanan noktaları [Arazi ve afet > Nokta bulutunu elle düzenle] ile düzelt.
- Çok büyük COPC dosyasından yalnızca bir alan almak için [3B > LiDAR > Büyük buluttan alan al (COPC)].
> Eş yükselti eğrisi çıkarma; 3B sahne açma

# İstatistik ve zaman

## Sıcak nokta analizi
? hotspot; suç haritası; kümelenme; suç yoğunluğu; kaza kara noktası; yoğunlaşan yer; moran; gi*; cluster
1. Katmanı aç. Tek tek olaylar yerine sayısal değeri olan alanlar ya da noktalar gerekir; örneğin mahalle başına kaza sayısı.
2. [İstatistik > Sıcak nokta ve küme > Sıcak nokta analizi (Gi*)] aracını aç, değer alanını seç ve “Çalıştır” düğmesine bas.
3. Kırmızılar yüksek, maviler düşük değerlerin anlamlı biçimde toplandığı yerlerdir.
- Yalnızca nokta kümelerini bulmak için [İstatistik > Sıcak nokta ve küme > Yoğunluğa göre kümele].
- Tarihli olaylarda yeni oluşan ya da yoğunlaşan yerler için [İstatistik > Zaman > Yükselen sıcak noktalar (uzay-zaman)].
> Her alandaki nesneleri sayma

## Kriging ile tahmin haritası
? kriging; jeoistatistik; variogram; tahmin haritası; hata haritası; geostatistical; kirlilik haritası; maden tenör
1. Ölçüm noktalarını aç. En az birkaç on nokta olması iyidir.
2. [İstatistik > Kriging > Kriging] aracını aç, değer alanını ve hücre boyutunu seç.
3. Yükseklik gibi yardımcı verin varsa “Yöntem” kutusundan yardımcı rasterli türü seç.
4. “Çalıştır” düğmesine bas. Çapraz doğrulama özeti haritaya eklenir; hatası küçük olan model daha iyidir.
5. Belirsizliği görmek için “Sonuç” kutusunda hata seçeneğiyle yeniden çalıştır.
> Noktalardan yüzey oluşturma

## İlişki arama: regresyon
? regresyon; korelasyon; neden sonuç; tahmin; gwr; hangi etken etkiliyor; bağımlı değişken; random forest tahmin
1. Açıklamak istediğin değer ve etkenler aynı katmanın sütunları olmalı.
2. [İstatistik > Regresyon > Regresyon] aracında bağımlı alanı ve açıklayıcı alanları seç.
3. Artıklar haritada kümeleniyorsa ilişki yere göre değişiyordur; [İstatistik > Regresyon > Yerel regresyon (GWR)] aracını dene.
4. Karmaşık ilişkiler ve başka yerler için tahmin gerekiyorsa [İstatistik > Regresyon > Rastgele ormanla tahmin].

## Zaman çubuğu ve animasyon
? zamanla değişim; animasyon; gif; tarihe göre oynat; time slider; hareketli harita
1. Tarih alanı olan bir katman ya da zamanlı raster aç.
2. [İstatistik > Zaman çubuğu] komutunu ver.
3. Tarih alanını ve adımı (gün, ay, yıl) seç, “Oynat” düğmesine bas.
4. “Animasyonu kaydet…” GIF dosyası üretir.
- “Baştan biriktir” kutusu eskileri de ekranda tutar.

# Ölçme, imar ve kadastro

## Nokta listesi (NCN, TXT, CSV) açma
? ncn; netcad; koordinat listesi; koordinat dosyası; txt nokta; total station; gps noktaları; nokta atma; arazi ölçüsü; aplikasyon noktası
1. [Ölçme ve imar > Nokta ve ölçü > Nokta listesi aç (NCN, TXT, CSV)] aracını aç.
2. Dosyayı ve “Sütun sırası” ayarını seç: ad, iki koordinat, isteğe bağlı kot ve kod.
3. Koordinat sisteminin EPSG kodunu yaz. TUREF 3° dilimleri 5253 (27°) ile 5259 (45°) arasındadır.
4. “Çalıştır” düğmesine bas. Noktalar yanlış yere düşerse sütun sırasını değiştir.
- Geri yazmak için [Ölçme ve imar > Nokta ve ölçü > Nokta listesi yaz (NCN)].
! Netcad çizim dosyası (`.ncz`) açılmaz. Netcad'den DXF ya da NCN olarak kaydet.
> Ölçüyle çizme: koordinat, kenar ve açı girme

## Parsel ayırma (ifraz) ve birleştirme (tevhid)
? ifraz; tevhid; parsel bölme; 500 metrekare ayır; hisse ayır; arsa bölme; parselleri birleştir; eşit parçaya böl
**İfraz:**
1. Bölünecek parseli seç ve [Ölçme ve imar > Parsel > İfraz: alana göre böl] aracını aç.
2. “Alanlar (m²)” kutusuna yaz: `500; 750; kalan`. Eşit bölmek için `4 eşit`.
3. Bölme yönünü ve varsa yol katmanını seç, “Çalıştır” düğmesine bas.
**Tevhid:**
1. Bitişik parselleri seç ve [Ölçme ve imar > Parsel > Tevhid: parselleri birleştir] aracını çalıştır.
! Sonuç ön hesaptır. Tescil dosyasını yetkili harita mühendisi hazırlar.
> Koordinat özet çizelgesi ve kroki; Nesneleri taşıma, bölme, birleştirme ve silme

## 18. madde uygulaması
? imar uygulaması; dop; düzenleme ortaklık payı; arazi ve arsa düzenlemesi; şuyulandırma; hamur kuralı; parselasyon
1. Kadastro parsellerini, düzenleme sınırını ve imar adalarını ayrı katmanlar olarak aç.
2. [Ölçme ve imar > Parsel > 18. madde uygulaması] aracını aç, katmanları, malik ve tapu alanı sütunlarını seç.
3. “Çalıştır” düğmesine bas. Ortaklık payı, yeni parseller ve cetveller eklenir.
- Sınırın içinde olup ada olmayan her yer kamu alanı sayılır.
! Ön dağıtımdır. Yapı durumu, en az cephe ve muvafakat hesaba katılmaz; yetkili mühendis denetlemelidir.

## Koordinat özet çizelgesi ve kroki
? kroki; aplikasyon krokisi; röperli kroki; köşe koordinatları; özet çizelge; parsel köşe listesi; aplikasyon
1. Parseli seç.
2. Köşe koordinatı, kenar ve semt tablosu için [Ölçme ve imar > Nokta ve ölçü > Koordinat özet çizelgesi].
3. Çıktıya hazır A4 sayfa için [Ölçme ve imar > Parsel > Kroki hazırla]. Türü seç: aplikasyon ya da röperli.
4. Röperli krokide bina ve direk gibi sabit nesnelerin katmanını ver.
5. Açılan sayfada “Dışa aktar” ile PDF al.
! Kroki ön hesaptır; resmî belge yerine geçmez.
> Kenarları ölçülendirme; Baskıya hazır sayfa (pafta) hazırlama

## Kenarları ölçülendirme
? cephe uzunluğu yaz; kenar uzunlukları; ölçü çizgisi; dimension; parsel ölçüleri
1. [Ölçme ve imar > Nokta ve ölçü > Kenarları ölçülendir] aracını aç.
2. Katmanı seç, ondalık sayısını ve kenardan uzaklığı ayarla.
3. “Çalıştır” düğmesine bas. Komşu parsellerin ortak kenarı bir kez yazılır.
- Yol kenarı gibi paralel çizgi için [Ölçme ve imar > Nokta ve ölçü > Paralel çiz].

## ED50 ile ITRF arasında ortak noktalarla dönüşüm
? ed50 itrf96; helmert; benzerlik dönüşümü; affin; uyuşumsuz nokta; eski kadastro; yerel koordinat; mevzi koordinat
1. Aynı noktaların eski ve yeni sistemdeki koordinatlarını iki ayrı nokta katmanı olarak aç. Nokta adları aynı olmalı.
2. [Ölçme ve imar > Nokta ve ölçü > Ortak noktalarla dönüştür] aracını aç.
3. Dönüştürülecek katmanı ve yöntemi seç, “Çalıştır” düğmesine bas.
4. Uyuşumsuz işaretlenen noktayı “Dışarıda bırakılacak noktalar” kutusuna yazıp yeniden çalıştır.
- Dışarıda bıraktığın noktalar denetim noktası olur. Kotlar değişmez.

# Çıktı ve paylaşım

## Hızlı harita çıktısı (PDF, PNG)
? yazdır; pdf al; resim olarak kaydet; ekran görüntüsü; harita kaydet; print; jpg
1. Haritayı çıktıda görünmesini istediğin yere getir.
2. [Dosya > Hızlı harita çıktısı] komutunu ver.
3. Başlığı ve sayfa boyutunu seç, “Dosya seç…” ile PDF ya da PNG adı ver.
- Lejant, kuzey oku ve ölçek kendiliğinden eklenir.
> Baskıya hazır sayfa (pafta) hazırlama

## Baskıya hazır sayfa (pafta) hazırlama
? layout; sayfa düzeni; lejant ekle; kuzey oku; ölçek çubuğu; antet; a3 çıktı; pafta hazırlama; logo; başlık ekleme
1. [Dosya > Yeni sayfa düzeni] komutunu ver; ad, başlık ve sayfa boyutu seç.
2. “Öğe ekle” ile lejant, ölçek, kuzey oku, metin, tablo ya da resim koy.
3. Öğeyi sürükleyerek yerleştir, sağ alt köşesinden boyutlandır, ayarları için çift tıkla.
4. Belirli bir ölçekte basmak için haritaya çift tıkla ve sabit ölçeği yaz.
5. “Dışa aktar” ile PDF ya da PNG al.
- Metinlerde `{ölçek}`, `{tarih}` ve `{proje}` kendiliğinden dolar.
> Seri pafta: her ilçe için ayrı sayfa; Pafta bölümlemesi ve grid

## Seri pafta: her ilçe için ayrı sayfa
? atlas; map series; çok sayfalı çıktı; her parsel için sayfa; data driven pages; toplu çıktı
1. Bir sayfa düzeni hazırla.
2. Sayfa penceresinde “Seri pafta” düğmesine bas.
3. Pafta sınırı katmanını (örneğin ilçeler) ve adını taşıyan alanı seç.
4. Başlığa `{pafta}` yazarsan her sayfada o yerin adı çıkar.
5. “Dışa aktar” ile bütün sayfaları al.

## Pafta bölümlemesi ve grid
? pafta indeksi; 1/25000 pafta; 1/5000; pafta adı bul; i29; kilometre gridi; koordinat ağı; graticule
1. [Sektör > Topoğrafik üretim > Pafta bölümlemesi] aracını aç.
2. Alanı ve ölçeği seç ya da pafta adını yaz: `I29-a1`
3. “Çalıştır” düğmesine bas.
- Haritaya kilometre gridi ya da enlem boylam ağı çizmek için [Sektör > Topoğrafik üretim > Grid ve coğrafi ağ].
! 1:10.000 pafta numaralarını, bildiğin bir paftayla karşılaştırarak kullan.

## Web haritası yapma
? internette paylaş; html harita; tarayıcıda aç; online harita; web sitesi; interaktif harita
1. [Paylaş > Web haritası oluştur] komutunu ver.
2. Katmanları ve tıklayınca görünecek alanları işaretle.
3. “Dosya seç…” ile kaydet. Tek bir HTML dosyası oluşur; çift tıklayınca tarayıcıda açılır.
! İşaretlediğin alanları, dosyayı alan herkes okuyabilir. Kişisel bilgi içeren alanları işaretleme.
> Ağda yayınlama (WMS)

## Ağda yayınlama (WMS)
? wms yayınla; sunucu; ofiste paylaş; ağda aç; ogc; servis yayınla; arcgis server
1. Yayınlanacak katmanları görünür yap.
2. [Paylaş > Ağda yayınla] penceresini aç.
3. Diğer bilgisayarlar da görecekse “Aynı ağdaki diğer bilgisayarlar da açabilsin” kutusunu işaretle.
4. “Yayını başlat” düğmesine bas ve çıkan adresi paylaş.
! Ağa açık yayında parola yoktur; aynı ağdaki herkes görebilir. Yayın, Pafta açık kaldıkça sürer.

## Projeyi başka bilgisayara taşıma
? proje paketi; verilerle birlikte gönder; paketle; map package; arkadaşıma gönder; taşıma
1. [Paylaş > Proje paketi oluştur] komutunu ver ve dosya adını seç. Haritalar, veriler ve sayfalar tek dosyada toplanır.
2. Diğer bilgisayarda [Paylaş > Proje paketi aç] ile aç.
! Bir veritabanından tek katman kullansan da dosyanın bütün katmanları pakete girer; program bunu önceden sorar.

## İş akışı: adımları listeleme ve izleme
? iş takibi; görev listesi; workflow; adım adım iş; süreç; kontrol listesi
1. [Paylaş > İş akışı] panelini aç ve “Yeni akış…” düğmesine bas.
2. “Adım ekle…” ile her işi yaz. İstersen açılacak aracı ve sorumluyu seç.
3. Çalışırken “Aracı aç” düğmesine bas. Araç çalışınca adım kendiliğinden biter.

# Saha

## Telefonla veri toplama
? arazide veri topla; mobil; survey123; collector; form; sahada fotoğraf; saha çalışması; telefon; anket
1. [Saha > Telefonla veri topla] penceresini aç.
2. Kayıtların yazılacağı klasörü seç. “Alanlar” kutusuna formun sorularını virgülle yaz.
3. “Toplamayı başlat” düğmesine bas. Windows güvenlik duvarı sorarsa özel ağlar için izin ver.
4. Telefonu aynı kablosuz ağa bağla ve karekodu kamerayla okut.
5. Telefon güvenlik uyarısı verirse gelişmiş bölümünden devam et; sertifika senin bilgisayarında üretilmiştir.
6. Formu doldurup gönder. Kayıt konumu ve fotoğrafıyla haritaya düşer.
! Bağlantı yokken kayıtlar telefonda bekler, ama sayfayı kapatma; bağlantısız yeniden açılmaz.
> Konumlu fotoğrafları haritaya koyma

## Konumlu fotoğrafları haritaya koyma
? fotoğraf ekle; gps fotoğraf; exif; resimleri haritada göster; 360 fotoğraf; panorama
1. [Saha > Konumlu fotoğraf ekle] ile fotoğrafları ya da [Saha > Fotoğraf klasörü ekle] ile klasörü seç.
2. Haritada noktayı seç; fotoğraf penceresi o fotoğrafı gösterir.
3. 360 derecelik fotoğrafta çevreye bakmak için sürükle.
! Telefonun kamerasında konum kaydı kapalıysa fotoğraf haritaya konamaz.

# Sektör işleri

## Yol kilometrajı ve olay tabloları
? kilometraj; doğrusal referans; linear referencing; karayolu; km taşı; kaza noktası km; yol envanteri
1. [Sektör > Doğrusal referans > Yol oluştur (ölçülendir)] ile aynı adlı çizgilerden ölçülü yol üret.
2. Km taşları varsa [Sektör > Doğrusal referans > Yolu noktalarla kalibre et].
3. Yol adı ve kilometre taşıyan tabloyu haritaya koymak için [Sektör > Doğrusal referans > Olayları yola yerleştir].
4. Haritadaki nesnenin kaçıncı kilometrede olduğunu bulmak için [Sektör > Doğrusal referans > Nesnelerin yol ölçüsünü bul].

## Havalimanı engel denetimi
? havacılık; mania; engel yüzeyi; pist; icao; annex 14; yükseklik sınırı havaalanı
1. Pist eksenini tek çizgi olarak çiz.
2. [Sektör > Havacılık > Engel sınırlama yüzeyleri] ile yüzeyleri üret; 3B sahnede kendi kotunda görünür.
3. Bina ve direkler için [Sektör > Havacılık > Engel denetimi].
! Resmî iş için SHGM'nin güncel yayınıyla karşılaştır.

## Derinlik ve denizcilik araçları
? batimetri; derinlik haritası; iskandil; deniz haritası; gemi; draft; liman; s57
1. Batimetri rasterini aç ya da iskandil noktalarından yüzey üret.
2. Derinlik basamakları için [Sektör > Denizcilik > Derinlik alanları].
3. Draftına göre geçilebilen yerler için [Sektör > Denizcilik > Gemi için güvenli alan].
4. Bir rotayı denetlemek için [Sektör > Denizcilik > Rota açıklığını denetle].
! Seyir için resmî deniz haritasının yerine geçmez.

## Bina içi plan ve rota
? kat planı; indoor; oda çıkarma; bina içi navigasyon; hastane planı; avm; dwg plan
1. Kat planını DXF olarak aç.
2. [Sektör > Bina içi > Plandan oda çıkar] ile duvar çizgilerinden odaları üret.
3. Koridor çizgilerini çiz; kat numarasını bir alana yaz.
4. [Sektör > Bina içi > Katlar arası rota] ile merdiven ve asansörü kullanan yolu bul.

## Haritayı sadeleştirme (genelleştirme)
? basitleştir; köşe azalt; dosya çok büyük; simplify; genelleştirme; küçük ölçek; yumuşatma
1. İl, ilçe ve parsel gibi bitişik alanlar için [Sektör > Genelleştirme > Ortak sınırları koruyarak sadeleştir].
2. Köşeli çizgiler için [Sektör > Genelleştirme > Yumuşat].
3. Küçük ölçekte binalar için [Sektör > Genelleştirme > Binaları genelleştir].

# Sorun çözme

## Klavye kısayolları
? kısayol tuşları; ctrl; hızlı tuş; klavye; shortcut
- **Kılavuz:** F1. Araç penceresinde basarsan o aracın sayfası açılır.
- **Çizerken:** Enter bitirir, Backspace son noktayı siler, Esc vazgeçer.
- Ctrl+N: [Dosya > Yeni proje]
- Ctrl+O: [Dosya > Proje aç]
- Ctrl+S: [Dosya > Projeyi kaydet]
- Ctrl+D: [Dosya > Veri aç]
- Ctrl+G: [Dosya > Dosya veritabanı (.gdb) aç]
- Ctrl+P: [Dosya > Hızlı harita çıktısı]
- Ctrl+L: [Dosya > Yeni sayfa düzeni]
- Ctrl+Z: [Düzenle > Geri al]
- Ctrl+Y: [Düzenle > Yinele]
- Ctrl+Del: [Düzenle > Seçilenleri sil]
- Ctrl+F: [Seçim > Özniteliğe göre seç]
- Ctrl+Shift+A: [Seçim > Seçimi temizle]
- Ctrl+Shift+F: [Katman > Süzgeç]
- Ctrl+K: [Harita > Yer ara]
- Ctrl+B: [Harita > Bu görünümü yer imlerine ekle]
- Ctrl+0: [Harita > Tümünü göster]
- Ctrl+Shift+Y: [Harita > Kaydırmalı karşılaştırma]
- Ctrl+T: [Analiz > Araç kutusu]
- Ctrl+M: [Analiz > Yeni model]
- Ctrl+Alt+P: [Analiz > Python penceresi]
- Ctrl+Shift+U: [Görüntü > Uydu görüntüsü bul]
- Ctrl+R: [Ağ ve konum > Haritada rota çiz]
- Ctrl+3: [3B > 3B sahne]
- Ctrl+Shift+G: [İstatistik > Yeni grafik]
- Ctrl+Shift+T: [İstatistik > Zaman çubuğu]

## Pafta'yı yeni sürüme geçirme
? güncelleme; yeni sürüm; update; sürüm kaç; kurulum; nasıl kurulur; projelerim silinir mi
1. Hangi sürümü kullandığına [Yardım > Pafta hakkında] ile bak.
2. Yeni Pafta-Windows zip dosyasını indir ve **yeni bir klasöre** çıkar.
3. İçindeki `Pafta.exe` dosyasını çalıştır.
- Projelerin ve verilerin program klasöründe durmaz; eski klasörü silmek onları silmez. Kendi dosyanı o klasöre koyduysan önce al.
- Pafta kendiliğinden güncellenmez.

## Kadastro parseli sorgulama
? tkgm; parsel sorgulama; ada parsel bul; tapu sorgu; kadastro verisi indir
Pafta, TKGM'nin parsel servisine bağlanmaz; servisin koşulları izinsiz program erişimini yasaklıyor.
1. Parselleri kurumundan ya da harita mühendisinden dosya olarak al ve [Dosya > Veri aç] ile aç.
2. Açtığın katmanda parseli bulmak için arama kutusuna ada ya da parsel numarasını yaz.
> Yer, koordinat ya da kayıt arama; Nokta listesi (NCN, TXT, CSV) açma

## Araç açılmıyor ya da “katmanı olmalı” diyor
? araç çalışmıyor; uygun katman yok; hata veriyor; menü pasif; katman seçilemiyor
Her araç belirli bir veri türü ister. İleti hangi türün eksik olduğunu yazar.
- **Raster katmanı olmalı:** bilgisayarındaki bir görüntü ya da yükseklik dosyası gerekir. Çevrimiçi altlık olmaz.
- **Nokta, çizgi ya da alan katmanı olmalı:** o türde bir katman aç ya da çiz.
- **En az iki uygun katman olmalı:** ikinci katmanı da haritaya ekle.
- **Başka bir işlem sürüyor:** alt satırdaki işlem bitince yeniden dene ya da “Vazgeç” düğmesine bas.

## Sonuç boş ya da eksik çıkıyor
? sonuç boş; eksik sonuç; kesişim boş; hiç kayıt yok; neden az; yanlış sonuç
1. Seçim kalmış olabilir. [Seçim > Seçimi temizle] komutunu ver; araçlar yalnızca seçili nesneleri kullanır.
2. Süzgeç açık olabilir. Katman listesinde süzgeç yazısı görüyorsan [Katman > Süzgeç] ile kaldır.
3. Katmanlar gerçekten üst üste mi, haritada bak. Değilse koordinat sistemini denetle.
4. Alanların geometrisi bozuksa [Düzenle > Topoloji denetimi] ile bul ve düzelt.
> Katman yanlış yerde görünüyor: koordinat sistemi tanımlama; Özniteliğe göre seçme

## Proje açılınca katman bulunamıyor
? dosya bulunamadı; veri kaynağı taşındı; klasör değişti; eksik katman; bağlantı koptu; ünlem işareti
Proje, verilerin kopyasını değil yerini saklar. Dosyayı taşır, silersen ya da adını değiştirirsen katman açılmaz.
1. Dosyayı eski yerine ve eski adına döndür, projeyi **kaydetmeden** yeniden aç.
2. Bu olmuyorsa dosyayı yeni yerinden [Dosya > Veri aç] ile ekle ve görünümünü yeniden ver.
- Aynı sorunu yaşamamak için veriyi ve projeyi birlikte taşı ya da proje paketi oluştur.
> Projeyi başka bilgisayara taşıma

## Program yavaş çalışıyor
? yavaş; donuyor; kasıyor; büyük veri; hızlandırma; ekran kartı; gpu; uzun sürüyor
1. Görmediğin katmanların işaretini kaldır; büyük katmanlara ölçek sınırı koy.
2. Yalnızca çalıştığın alanı ayrı bir dosyaya al: [Analiz > Kes] ya da [Raster > Dönüştür > Rasteri kes].
3. Yapay zekâ araçları için [Görüntü > Ekran kartıyla hızlandırma] penceresinde “Hızı dene” düğmesine bas.
4. Uzun süren işi “Vazgeç” düğmesiyle durdurabilirsin.
> Katmanı belli ölçekte gösterme ya da gizleme

## Türkçe harfler bozuk görünüyor
? karakter sorunu; ş ğ ı bozuk; encoding; utf-8; soru işareti; türkçe karakter; cpg
Eski Shapefile ve CSV dosyaları harf kodlamasını yazmayabilir.
1. Dosyayı üreten programda UTF-8 olarak yeniden kaydet. Excel'de CSV UTF-8 türünü seç.
2. Shapefile yerine GeoPackage kullanmak bu sorunu ortadan kaldırır.
3. Birkaç kayıt bozuksa öznitelik tablosunda hücreye çift tıklayarak düzelt.

## ArcGIS Pro'daki işin Pafta'daki karşılığı
? arcgis karşılığı; arcgis pro; geoprocessing; arcmap'te nasıldı; esri; geçiş; toolbox
- Add Data: [Dosya > Veri aç]
- Definition Query: [Katman > Süzgeç]
- Symbology, Labeling: [Katman > Görünüm]
- Attribute Table: [Katman > Öznitelik tablosu]
- Calculate Field: [Düzenle > Alan hesapla]
- Add Join: [Düzenle > Tablo birleştir]
- Buffer: [Analiz > Tampon bölge]. Clip: [Analiz > Kes]. Erase: [Analiz > Fark]
- Dissolve: [Analiz > Kaynaştır]. Spatial Join: [Analiz > Konuma göre birleştir]
- Project: [Analiz > Koordinat dönüştür]. Define Projection: [Katman > Koordinat sistemini tanımla]
- Raster Calculator: [Raster > Hesap > Raster hesaplayıcı]. Zonal Statistics: [Raster > Hesap > Bölge istatistiği]
- ModelBuilder: [Analiz > Yeni model]. Python Window: [Analiz > Python penceresi]
- Layout: [Dosya > Yeni sayfa düzeni]. Map Series: sayfa penceresinde “Seri pafta”
- Georeference: [Görüntü > Coğrafi referansla]. Local Scene: [3B > 3B sahne]
- Create Feature Class: [Düzenle > Yeni katman]
"""
