# Literatür notları

Ders yönergesindeki şablon: **problem · veri · yöntem · sonuç · sınırlılık**. Notlar, kaynağın özet/tanıtım bilgisine
dayanır; bir sayı bildiriye alınmadan önce aslından kontrol edilmelidir.

## Görevin kendisi

**Kallis vd. (2024), NLBSE’24 araç yarışması.**
Problem: issue raporlarını hata / özellik / soru olarak sınıflandırmak. Veri: 5 GitHub projesi, 3.000 etiketli issue
(1.500 eğitim, 1.500 test). Yöntem: proje başına ayrı sınıflandırıcı; SetFit baseline’ı. Sonuç: SetFit baseline’ının
projeler arası ortalama F1 değeri 0,827 (depo README’si). Sınırlılık: yalnızca proje içi protokol.

**Kallis, Di Sorbo, Canfora, Panichella (2019; 2021), Ticket Tagger.**
Problem: yeni GitHub issue’larını otomatik etiketlemek. Veri: GitHub’dan toplanan etiketli issue’lar. Yöntem: fastText
tabanlı sınıflandırıcı ve GitHub uygulaması. Sonuç: başlık/gövde metninden tür tahmini uygulanabilir. Sınırlılık:
etiketler proje sahiplerinin etiketleme alışkanlığına bağlıdır.

## Sorun alanı ve etiket kalitesi

**Antoniol vd. (2008), CASCON.**
Problem: değişiklik isteği hata mı, iyileştirme mi? Veri: Mozilla, Eclipse, JBoss izleyicileri. Yöntem: metin tabanlı
sınıflandırıcılar (karar ağacı, naive Bayes, lojistik regresyon). Sonuç: metin tek başına %77–82 doğruluk verir.
Sınırlılık: ikili ayrım, eski veri.

**Herzig, Just, Zeller (2013), ICSE.**
Problem: hata olarak açılan raporların ne kadarı gerçekten hata? Veri: beş projeden 7.000’den fazla rapor, elle
incelenmiş. Yöntem: elle yeniden sınıflandırma. Sonuç: hata raporlarının %33,8’i hata değil. Sınırlılık: Java projeleri.

**Kochhar, Le, Lo (2014), MSR.**
Problem: yanlış etiketlenen raporlar hata yeri bulma (bug localization) çalışmalarını etkiler mi? Yöntem: Herzig vd.
etiketleri üzerinde karşılaştırma. Sonuç: değerlendirmeden önce issue raporlarının temizlenmesi gerekir.

**Fan, Xia, Lo, Hassan (2020), IEEE TSE.**
Problem: gelen hata raporu geçerli mi? Veri: beş projeden 560.697 rapor. Yöntem: 33 özellik + random forest.
Sonuç: geçerli raporlar için F1 0,74, AUC 0,81. Sınırlılık: farklı görev (geçerlilik), özellik mühendisliği gerekir.

**Zimmermann vd. (2009), ESEC/FSE.**
Problem: bir projede öğrenilen hata tahmin modeli başka projede çalışır mı? Yöntem: çok sayıda projeler arası
deney. Sonuç: projeler arası aktarım çoğu durumda başarısızdır. Bu çalışmadaki LOPO protokolünün gerekçesidir.

## Issue sınıflandırmada dönüştürücüler

**Izadi, Akbari, Heydarnoori (2022), EMSE.** Amaç ve öncelik tahmini; ince ayarlı RoBERTa; büyük GitHub verisi.
**Izadi (2022), NLBSE, CatIss.** RoBERTa tabanlı hata/özellik/soru sınıflandırıcısı; yaklaşık 80 bin test issue’ında
mikro-F1 %87,2. Sınırlılık: büyük eğitim kümesi (bu çalışmadaki 300’lük kümelerle karşılaştırılamaz).
**Siddiq, Santos (2022), NLBSE.** BERT tabanlı issue sınıflandırma.
**Colavito, Lanubile, Novielli (2022; 2023), NLBSE.** Önceden eğitilmiş modellerle ve az örnekli öğrenmeyle (SetFit)
issue sınıflandırma; küçük, elle doğrulanmış veride iyi sonuçlar.
**Aracena vd. (2024), NLBSE.** Büyük dil modeli API’si ile issue sınıflandırma.
**von der Mosel, Trautsch, Herbold (2022), IEEE TSE.** Yazılım mühendisliği metinlerine özel ön eğitim (seBERT);
genel amaçlı modellerin YM sözcüklerini her zaman iyi temsil etmediğini gösterir.

## Yöntemler

**Devlin vd. (2019), BERT** ve **Liu vd. (2019), RoBERTa** (ön eğitimli dönüştürücü kodlayıcılar).
**Song vd. (2020), MPNet** (SetFit’in gövdesi). **Reimers, Gurevych (2019), Sentence-BERT** (cümle gömmeleri).
**Tunstall vd. (2022), SetFit** (karşıt ince ayar + lojistik regresyon başlığı).
**Joulin vd. (2017), fastText** (n-gram torbası üzerinde doğrusal model).

## İstatistik

**Demšar (2006)** çok veri kümesinde sınıflandırıcı karşılaştırması (Friedman, Nemenyi).
**Dietterich (1998)** ve **McNemar (1947)** tek test kümesinde eşleştirilmiş test.
**Holm (1979)** çoklu karşılaştırma düzeltmesi. **Cliff (1993)** sıralamaya dayalı etki büyüklüğü.
