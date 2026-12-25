"""Result-independent parts of the reports (introduction, related work, method). `C` is a lib.Cites instance."""
from lib import sc


def intro(C):
    return f"""
<h2>{sc('I. Giriş')}</h2>
<p class="ni">Açık kaynak projeleri sürekli bir issue akışı alır: hata bildirimleri, özellik istekleri ve kullanım soruları aynı
kuyrukta birikir. Bir raporun türü, kimin ne zaman ilgileneceğini belirler. Tür bilgisi araştırma için de önemlidir: Herzig
vd., hata olarak açılan raporların %33,8’inin aslında hata olmadığını ve bunun hata tahmini çalışmalarında yanlılık
yarattığını göstermiştir {C('herzig')}. Bu nedenle issue raporlarının metinden otomatik sınıflandırılması; klasik metin
madenciliğinden {C('antoniol')} Ticket Tagger gibi GitHub araçlarına {C('tt19', 'tt21')}, ince ayarlı dönüştürücülere
{C('izadi', 'catiss')} ve az örnekli öğrenmeye {C('colavito')} uzanan geniş bir literatür oluşturmuştur. NLBSE’24 araç
yarışması görevi beş projeden 3.000 etiketli issue ile standartlaştırmıştır {C('nlbse')}.</p>
<p><b class="k">Boşluk.</b> Yarışmanın resmî protokolü her proje için ayrı bir sınıflandırıcı eğitir ve aynı projenin diğer
issue’ları üzerinde sınar. Oysa gerçek kullanımda araç, etiketli verisi olmayan yeni depolarla da karşılaşır. Projeler arası
aktarımın yazılım mühendisliği tahmin görevlerinde kırılgan olduğu bilinmektedir {C('zimmermann')}; büyük önceden eğitilmiş
modellerin basit kelime torbası sınıflandırıcılarına üstünlüğünün küçük eğitim kümelerinde (proje başına 300 issue) ve proje
değiştiğinde sürüp sürmediği ise aynı bölmeler üzerinde, eşleştirilmiş istatistiksel testlerle nadiren incelenmiştir.</p>
<p><b class="k">Araştırma soruları ve hipotezler</b> (ana deneylerden önce öneri belgesinde sabitlenmiştir):</p>
<ul class="rq">
<li><b class="k">AS1/H1:</b> Proje içi protokolde ince ayarlı dönüştürücüler (SetFit, RoBERTa), TF-IDF sınıflandırıcılarından
(LR, SVM) ve fastText’ten daha yüksek projeler arası ortalama makro-F1 elde eder.</li>
<li><b class="k">AS2/H2:</b> Projeyi-dışarıda-bırak (LOPO) değerlendirmesinde makro-F1 her model için proje içi değerlendirmeden
anlamlı biçimde düşüktür; düşüş dönüştürücülerde TF-IDF modellerinden daha küçüktür.</li>
<li><b class="k">AS3/H3:</b> Başlığa ek olarak issue gövdesini kullanmak makro-F1’i artırır; eğitim kümesi küçüldükçe
(%25, %50, %100) dönüştürücülerin TF-IDF’e üstünlüğü artar.</li>
</ul>
<p><b class="k">Katkılar.</b> (i) Altı sınıflandırıcının aynı bölmelerde üç protokolle (proje içi, birleşik, LOPO)
karşılaştırılması; (ii) girdi alanı, eğitim verisi miktarı ve kırpma uzunluğu ablasyonları; (iii) güven aralığı, etki
büyüklüğü ve çoklu karşılaştırma düzeltmesi içeren bir istatistik planı; (iv) tek komutla yeniden üretilebilen kod ve
tüm koşuların tahminleri.</p>
"""


def related(C):
    return f"""
<h2>{sc('II. İlgili Çalışmalar')}</h2>
<h3>A. Issue raporu sınıflandırma</h3>
<p class="ni">Antoniol vd. {C('antoniol')}, rapor metninin tek başına hataları diğer değişiklik isteklerinden %77–82
doğrulukla ayırabildiğini göstermiştir. Ticket Tagger {C('tt19', 'tt21')} yeni GitHub issue’larını hata, geliştirme veya
soru olarak etiketleyen fastText tabanlı bir araçtır. Izadi vd. {C('izadi')} issue raporlarının amacını ve önceliğini ince
ayarlı RoBERTa ile tahmin etmiş; CatIss {C('catiss')} yaklaşık 80 bin test issue’ında %87,2 mikro-F1 bildirmiştir. NLBSE
yarışmalarında BERT ailesi modeller {C('siddiq', 'colavito22')}, az örnekli öğrenme {C('colavito')} ve büyük dil modeli
API’leri {C('aracena')} denenmiştir. NLBSE’24’te organizatörler SetFit baseline’ı için proje içi protokolde 0,827 projeler
arası ortalama F1 bildirmektedir {C('nlbse')}.</p>
<h3>B. Etiket kalitesi ve projeler arası aktarım</h3>
<p class="ni">İzleyici etiketleri gürültülüdür: yanlış sınıflanan raporlar hata tahminini {C('herzig')} ve hata yeri bulma
değerlendirmelerini {C('kochhar')} etkiler; hangi raporların geçerli olduğu ayrı bir tahmin problemidir {C('fan')}. Bir
projede öğrenilen modellerin başka projeye aktarımı ise hata tahmininde çoğunlukla başarısız bulunmuştur
{C('zimmermann')}. Bu gözlemler, proje içi başarımın yeni bir depoya genellenebilirlik hakkında az bilgi verebileceğine
işaret eder.</p>
<h3>C. Metin modelleri</h3>
<p class="ni">BERT {C('bert')} ve RoBERTa {C('roberta')} ön eğitimli dönüştürücü kodlayıcılardır. SetFit {C('setfit')},
bir cümle dönüştürücüsünü {C('sbert')} (burada MPNet {C('mpnet')}) karşıt çiftlerle ince ayarlayıp gömmeleri üzerinde hafif
bir sınıflandırıcı eğitir. fastText {C('fasttext')} doğrusal bir n-gram torbası modelidir. Genel amaçlı ön eğitimli
modellerin yazılım mühendisliği sözcüklerini her zaman iyi temsil etmediği gösterilmiştir {C('vdmosel')}; bu durum güçlü
klasik baseline’ları karşılaştırmada tutmak için bir gerekçedir. Bu çalışma yeni bir mimari önermez; fark, iki model
ailesini aynı bölmelerde ve görülmemiş proje koşulunda, eşleştirilmiş istatistiklerle karşılaştırmasıdır.</p>
"""


def data_and_method(C, eda):
    """III. Method."""
    from lib import dc, pct, thou
    J = eda["vocab_jaccard_top1000"]
    jv = [J[a][b] for a in J for b in J[a] if a != b]
    cb = eda["code_block_rate_by_label"]
    return f"""
<h2>{sc('III. Yöntem')}</h2>
<h3>A. Veri seti ve keşifsel analiz</h3>
<p class="ni">NLBSE’24 veri seti {C('nlbse')} bitcoin, react, vscode, opencv ve tensorflow projelerinden {thou(eda['n_train'] + eda['n_test'])}
issue içerir (başlık, gövde, tarih, etiket: hata, özellik, soru). Resmî bölmede proje ve sınıf başına 100 eğitim, 100 test
issue’ı vardır; veri dengelidir ve issue’lar {eda['created_range'][0][:7]} ile {eda['created_range'][1][:7]} arasında
açılmıştır. Dosyalar resmî depodan sabit bir commit’ten (<span class="mono">4fc95d4</span>) indirilir ve SHA-256 ile
doğrulanır. Depodaki lisans dosyası boş olduğundan veri yalnızca araştırma için kullanılır ve yeniden dağıtılmaz. Medyan
issue {eda['median_title_words']:.0f} başlık ve {eda['median_body_words']:.0f} gövde kelimesi içerir; gövdelerin
%{pct(eda['frac_body_over_200_words'], 0)}’i 200 kelimeyi aşar. Kod bloğu oranı hata raporlarında %{pct(cb['bug'], 0)},
özellik isteklerinde %{pct(cb['feature'], 0)}, sorularda %{pct(cb['question'], 0)}’dir. Projelerin en sık 1.000 kelimelik
sözlükleri yalnızca {dc(f'{min(jv):.2f}')}–{dc(f'{max(jv):.2f}')} örtüşür (Şek. 1). Aykırı ve sorunlu kayıtlar: test
bölmesinde {eda['empty_body_test']} boş gövde, eğitimde birebir kopyası bulunan {eda['exact_overlap_train_test']} test
issue’ı ve iki farklı etiket taşıyan bir metin. Resmî bölme değiştirilmemiş, bu kayıtlar çıkarılarak duyarlılık analizi
yapılmıştır.</p>
<h3>B. Ön işleme ve modeller</h3>
<p class="ni">Girdi, başlık ve gövdenin birleşimidir; örnekleme veya yeniden dengeleme yapılmamıştır. Bölmeler her ön
işlemeden önce sabittir; sözcük dağarcığı ve IDF yalnızca eğitim verisinden öğrenilir.</p>
<p><b class="k">Kural tabanlı (baseline):</b> başlıkta soru işareti veya “how/why/what” türü başlangıç → soru; hata sözcüğü
(error, crash, bug…) → hata; aksi hâlde özellik.</p>
<p><b class="k">TF-IDF + LR / SVM:</b> küçük harf, 1–2 kelimelik n-gramlar, min_df = 2, alt doğrusal TF, en çok 50.000
özellik; scikit-learn {C('sklearn')}. C değeri (LR: 0,1–100; SVM: 0,01–10) her koşuda eğitim verisi içinde 5 katlı
tabakalı çapraz doğrulamayla seçilir.</p>
<p><b class="k">fastText</b> {C('fasttext')}: 100 devir; öğrenme oranı (0,05; 0,1; 0,5) ve n-gram (1; 2) aynı biçimde
5 katlı çapraz doğrulamayla seçilir (ıraksayan ayarlar elenir).</p>
<p><b class="k">SetFit</b> {C('setfit')}: all-mpnet-base-v2 {C('mpnet', 'sbert')} gövdesi, 1 karşıt öğrenme devri,
yığın 16, num_iterations = 1, lojistik regresyon başlığı; 256 belirteçte kırpma.</p>
<p><b class="k">RoBERTa</b> {C('roberta')}: roberta-base, AdamW {C('adamw')} (öğrenme oranı 2·10<sup>−5</sup>, ağırlık
sönümü 0,01, %10 ısınma), yığın 16, 256 belirteç. Eğitim verisinin tabakalı %15’i doğrulama için ayrılır; eğitim kümesi
500 issue’ya kadarsa 8, daha büyükse 4 devir eğitilir ve doğrulama makro-F1’i en yüksek devir kullanılır. Uygulama
Transformers kütüphanesiyledir {C('hf')}.</p>
<h3>C. Protokoller</h3>
<p class="ni">(a) <i>Proje içi</i> (resmî): proje başına bir sınıflandırıcı, 300 → 300 issue. (b) <i>Birleşik</i>: 1.500
eğitim issue’ının tamamıyla tek model. (c) <i>LOPO</i>: diğer dört projenin 1.200 issue’ı ile eğitim, dışarıda bırakılan
projede test (Şek. 2). Üç protokol de aynı test issue’larında değerlendirildiği için karşılaştırmalar eşleştirilmiştir.</p>
<h3>D. Metrikler ve istatistiksel analiz</h3>
<p class="ni">Birincil metrik, proje başına makro-F1’in beş proje üzerindeki ortalamasıdır. Her yapılandırmanın beş tohumla
koşulması planlanmıştır (model başlatma, yığın sırası, CV/doğrulama bölmesi, alt örnekleme); ortalama ± standart sapma
verilir (gerçekleşen tohum sayıları Bölüm IV’te). %95 güven
aralıkları test issue’larının proje içinde tabakalı bootstrap’iyle (10.000 örnek; tüm modellerde aynı örnekler)
hesaplanır; model farkları bu eşleştirilmiş dağılımdan sınanır ve protokol içinde Holm yöntemiyle {C('holm')} düzeltilir.
Ayrıca her proje için tohumların çoğunluk tahmini üzerinde kesin McNemar testi {C('mcnemar', 'dietterich')} (Holm
düzeltmeli), beş proje üzerinde Friedman testi ve Nemenyi kritik farkı {C('demsar')} (güç düşük olduğundan keşifsel), ek
olarak eşleştirilmiş t ve Wilcoxon testleri raporlanır. Etki büyüklükleri: proje ortalamaları üzerinde eşleştirilmiş Cohen
d ve proje×tohum değerleri üzerinde Cliff δ {C('cliff')}. α = 0,05.</p>
"""


def setup(C, env):
    """IV. Experimental setup."""
    from lib import table
    p = env["packages"]
    variables = table("I", "Deney değişkenleri.", ["Tür", "Değişken", "Düzeyler"], [
        ["Bağımsız", "Model", "kural, LR, SVM, fastText, SetFit, RoBERTa"],
        ["Bağımsız", "Protokol", "proje içi, birleşik, LOPO"],
        ["Bağımsız", "Girdi", "başlık, gövde, başlık+gövde"],
        ["Bağımsız", "Eğitim oranı", "%25, %50, %100 (tabakalı)"],
        ["Kontrol", "Kırpma", "256 belirteç (dönüştürücüler)"],
        ["Bağımlı", "Başarım", "makro-F1 (ayrıca P, R, doğruluk)"],
        ["Bağımlı", "Maliyet", "eğitim ve çıkarım süresi"],
        ["Kontrol", "Veri", "resmî bölmeler, aynı test issue’ları"],
        ["Kontrol", "Tohumlar", "42–46 (bkz. metin)"],
        ["Kontrol", "Ortam", "aynı makine ve sürümler"],
    ], align="lll")
    return f"""
<h2>{sc('IV. Deney Düzeni')}</h2>
<p class="ni">Ana karşılaştırma üç protokolden oluşur. Kural tabanlı ve klasik modeller (LR, SVM, fastText) beş tohumla
(42–46), RoBERTa üç tohumla (42–44), SetFit tek tohumla (42) koşulmuştur. Ablasyonlar proje içi protokoldedir: girdi ve
eğitim oranı klasik modellerde beş tohumla eksiksiz yapılmış; dönüştürücülerde yalnızca H3 için gereken RoBERTa %25 eğitim
oranı koşusu (tek tohum) yapılabilmiştir (Tablo I).</p>
{variables}
<p><b class="k">Donanım ve yazılım.</b> {env['machine']} (GPU: MPS), {env['os']}; Python {env['python']}, PyTorch
{p['torch']}, Transformers {p['transformers']}, SetFit {p['setfit']}, scikit-learn {p['scikit-learn']}, fastText
{p['fasttext']}. Tüm koşuların yapılandırması, tahminleri ve süreleri <span class="mono">results/runs/</span> altında
saklanır; tablo ve şekiller yalnızca bu dosyalardan üretilir.</p>
<p><b class="k">Öneriden sapmalar.</b> (1) SetFit şablonundaki num_iterations = 20 yerine 1 kullanılmıştır (hesaplama
süresi). (2) RoBERTa için denenen ilk ayar (5·10<sup>−5</sup>, erken durdurma) öğrenme başlamadan eğitimi durdurduğundan
bırakılmıştır; yeni ayar yalnızca bir projenin eğitim/doğrulama bölmesinde seçilmiştir. Bırakılan ayarın tek koşusu test
issue’larında puanlanmış, ancak sonuçlara alınmamış ve seçimde kullanılmamıştır. (3) Şablonun metin temizliği (kod
bloklarını ve bağlantıları silme) uygulanmamıştır. (4) Hesaplamalar Colab yerine yerel makinede yapılmıştır. (5) <b>Süre kısıtı:</b> teslim tarihi nedeniyle dönüştürücü
planı deneyler sürerken küçültülmüştür: RoBERTa beş yerine üç, SetFit bir tohum; dönüştürücülerde girdi ve kırpma
uzunluğu ablasyonları koşulmamıştır. Karar verildiğinde klasik modellerin ve RoBERTa’nın ara sonuçları görülmüştü; bu,
sonuçlar yorumlanırken dikkate alınmalıdır.</p>
"""
