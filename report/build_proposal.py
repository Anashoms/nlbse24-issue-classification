"""Araştırma önerisi PDF'ini üretir (kapak + 2 sayfalık IEEE tarzı öneri) — Türkçe sürüm.

Metindeki tüm sayılar results/*.json|csv dosyalarından okunur (src/eda.py, baseline.py, figures.py çıktıları):
    python report/build_proposal.py
"""
import json
import os
from pathlib import Path

os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")
import pandas as pd  # noqa: E402
from weasyprint import HTML  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
eda = json.loads((RES / "eda_summary.json").read_text())
ps = json.loads((RES / "pilot_stats.json").read_text())
per = pd.read_csv(RES / "baseline_per_repo.csv")

NAME = "MHD ANAS DAAS"
_no = ROOT / "student_no.txt"
NO = _no.read_text().strip() if _no.exists() else "XXXXXXXXXX"
TITLE = "GitHub Issue Raporlarının Sınıflandırılması: Projeler Arası Değerlendirmede Dönüştürücü ve Klasik Metin Modelleri"

# ------------------------------------------------------------------ references (IEEE order of first citation)
REFS = {
    "nlbse": "R. Kallis, G. Colavito, A. Al-Kaswan, L. Pascarella, O. Chaparro, and P. Rani, “The NLBSE’24 tool competition,” <i>Proc. 3rd Int. Workshop on Natural Language-based Software Engineering (NLBSE’24)</i>, 2024.",
    "herzig": "K. Herzig, S. Just, and A. Zeller, “It’s not a bug, it’s a feature: How misclassification impacts bug prediction,” <i>Proc. ICSE</i>, 2013, pp. 392–401.",
    "antoniol": "G. Antoniol, K. Ayari, M. Di Penta, F. Khomh, and Y.-G. Guéhéneuc, “Is it a bug or an enhancement? A text-based approach to classify change requests,” <i>Proc. CASCON</i>, 2008, doi: 10.1145/1463788.1463819.",
    "tt19": "R. Kallis, A. Di Sorbo, G. Canfora, and S. Panichella, “Ticket Tagger: Machine learning driven issue classification,” <i>Proc. IEEE ICSME</i>, 2019, pp. 406–409.",
    "tt21": "R. Kallis, A. Di Sorbo, G. Canfora, and S. Panichella, “Predicting issue types on GitHub,” <i>Sci. Comput. Program.</i>, vol. 205, art. 102598, 2021.",
    "izadi": "M. Izadi, K. Akbari, and A. Heydarnoori, “Predicting the objective and priority of issue reports in software repositories,” <i>Empir. Softw. Eng.</i>, vol. 27, no. 2, 2022.",
    "colavito": "G. Colavito, F. Lanubile, and N. Novielli, “Few-shot learning for issue report classification,” <i>Proc. IEEE/ACM 2nd Int. Workshop on NLBSE</i>, 2023, pp. 16–19.",
    "aracena": "G. Aracena, K. Luster, F. Santos, I. Steinmacher, and M. A. Gerosa, “Applying large language models API to issue classification problem,” <i>Proc. NLBSE’24</i>, 2024, arXiv:2401.04637.",
    "zimmermann": "T. Zimmermann, N. Nagappan, H. Gall, E. Giger, and B. Murphy, “Cross-project defect prediction: A large scale experiment on data vs. domain vs. process,” <i>Proc. ESEC/FSE</i>, 2009, pp. 91–100.",
    "roberta": "Y. Liu <i>et al.</i>, “RoBERTa: A robustly optimized BERT pretraining approach,” arXiv:1907.11692, 2019.",
    "sbert": "N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese BERT-networks,” <i>Proc. EMNLP-IJCNLP</i>, 2019, pp. 3982–3992.",
    "setfit": "L. Tunstall <i>et al.</i>, “Efficient few-shot learning without prompts,” arXiv:2209.11055, 2022.",
    "fasttext": "A. Joulin, E. Grave, P. Bojanowski, and T. Mikolov, “Bag of tricks for efficient text classification,” <i>Proc. EACL</i>, vol. 2, 2017, pp. 427–431.",
    "demsar": "J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” <i>J. Mach. Learn. Res.</i>, vol. 7, pp. 1–30, 2006.",
    "dietterich": "T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” <i>Neural Comput.</i>, vol. 10, no. 7, pp. 1895–1923, 1998.",
    "mcnemar": "Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153–157, 1947.",
    "holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” <i>Scand. J. Statist.</i>, vol. 6, no. 2, pp. 65–70, 1979.",
    "sklearn": "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825–2830, 2011.",
    "hf": "T. Wolf <i>et al.</i>, “Transformers: State-of-the-art natural language processing,” <i>Proc. EMNLP: System Demonstrations</i>, 2020, pp. 38–45.",
}
order = []


def C(*keys):
    """IEEE tarzı atıf; numaralar ilk görünme sırasına göre atanır."""
    nums = []
    for k in keys:
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    return ", ".join(f"[{n}]" for n in nums)


def tr_upper(t):
    return t.replace("i", "İ").replace("ı", "I").upper()


def sc(text):
    """Küçük büyük harf (small caps) başlık: ilk harf büyük, kalanı küçültülmüş büyük harf."""
    out = []
    for w in text.split(" "):
        if w and w[0].isalpha():
            out.append(f"{tr_upper(w[0])}<span style='font-size:8pt'>{tr_upper(w[1:])}</span>")
        else:
            out.append(w)
    return " ".join(out)


def dc(s):
    return s.replace(".", ",")


def n1(x, sign=""):
    """Ondalık virgüllü ve tipografik eksi işaretli sayı."""
    return dc(f"{x:{sign}.1f}").replace("-", "−")


def pct(x, d=1):
    return dc(f"{100 * x:.{d}f}")


def cell(model, proto):
    s = ps["summary"][f"{model}|{proto}"]
    return f"{pct(s['mean'])} <span style='color:#555'>[{pct(s['lo'])}; {pct(s['hi'])}]</span>"


def thou(n):
    return f"{n:,}".replace(",", ".")


lr_w, lr_l = ps["summary"]["TF-IDF + LR|within"]["mean"], ps["summary"]["TF-IDF + LR|lopo"]["mean"]
d_lr, d_svm = ps["TF-IDF + LR: within - lopo"], ps["TF-IDF + SVM: within - lopo"]
d_pool = ps["TF-IDF + LR: pooled - within"]
pv = per[(per.model == "TF-IDF + LR")].pivot_table(index="repo", columns="protocol", values="macro_f1")
drop = (pv["within"] - pv["lopo"]).sort_values()
worst, best = drop.index[-1], drop.index[0]
short = lambda r: r.split("/")[1]
J = eda["vocab_jaccard_top1000"]
jvals = [J[a][b] for a in J for b in J[a] if a != b]
jlo, jhi = dc(f"{min(jvals):.2f}"), dc(f"{max(jvals):.2f}")
GA = lambda d: f"%95 GA [{n1(100 * d['lo'])}; {n1(100 * d['hi'])}]"

# ------------------------------------------------------------------ metin
abstract = (
    "Issue takip sistemleri çok farklı türde raporlar alır; bir raporun hata, özellik isteği ya da soru olduğunu bilmek "
    "önceliklendirmenin ön koşuludur. NLBSE’24 veri seti, beş GitHub projesinden 3.000 dengeli ve etiketli issue sunar; ancak "
    "yayımlanmış baseline sonuçları yalnızca proje içinde değerlendirilmiştir. Bu öneri, klasik sınıflandırıcıları (TF-IDF ile "
    "lojistik regresyon veya doğrusal SVM, fastText) ve ince ayarlı dönüştürücü modelleri (SetFit, RoBERTa); resmî proje içi "
    "protokol ile görülmemiş bir depoyu simüle eden daha katı bir projeyi-dışarıda-bırak (LOPO) protokolü altında, aynı "
    "bölmeler, beş tohum ve önceden sabitlenmiş hipotezlerle karşılaştırmayı planlar. <b>İlerleme:</b> literatür taraması, veri "
    "edinimi, keşifsel analiz ve TF-IDF pilot çalışması tamamlanmıştır. Pilotta lojistik regresyonun makro-F1 değeri proje "
    f"içinde %{pct(lr_w)}’den LOPO’da %{pct(lr_l)}’e düşmektedir (fark {n1(100 * d_lr['mean'])} puan; {GA(d_lr)}). "
    "Dönüştürücü deneyleri, ablasyonlar ve istatistiksel analiz henüz yapılacaktır."
)

intro = f"""
<h2>{sc('I. Giriş')}</h2>
<p class="ni">Açık kaynak projeler; hata bildirimlerini, özellik isteklerini ve soruları karışık biçimde içeren sürekli bir issue
akışı alır. Rapor türü önceliklendirmeyi belirler ve araştırma için de önemlidir: Herzig vd., beş projede hata olarak açılan
raporların %33,8’inin aslında hata olmadığını ve bunun hata tahmini çalışmalarında yanlılığa yol açtığını göstermiştir
{C('herzig')}. Otomatik sınıflandırma bu nedenle metin madenciliği tabanlı sınıflandırıcılardan {C('antoniol')} Ticket Tagger gibi
GitHub araçlarına {C('tt19', 'tt21')}, ince ayarlı RoBERTa modellerine {C('izadi')} ve az örnekli öğrenmeye {C('colavito')}
uzanan uzun bir geçmişe sahiptir. NLBSE’24 araç yarışması görevi, beş projeden 3.000 etiketli issue ile standartlaştırmıştır
{C('nlbse')}.</p>
<p>Ancak resmî protokol her proje için ayrı bir sınıflandırıcı eğitir ve aynı projenin diğer issue’ları üzerinde sınar; oysa
gerçek kullanımda araç, eğitimde hiç görmediği depolarla karşılaşır. Projeler arası aktarım, ilgili yazılım mühendisliği
tahmin görevlerinde kırılgandır {C('zimmermann')}; büyük önceden eğitilmiş modellerin basit kelime torbası sınıflandırıcılarına
üstünlüğünün (i) küçük eğitim kümelerinde (proje başına 300 issue) ve (ii) proje değiştiğinde sürüp sürmediği belirsizdir. Bu
nedenle tek bir hat içinde kontrollü bir karşılaştırma planlanmış; araştırma soruları (AS) ve hipotezler (H) ana deneylerden
önce sabitlenmiştir:</p>
<ul class="rq">
<li><b class="k">AS1/H1:</b> Proje içi protokolde ince ayarlı dönüştürücüler (SetFit, RoBERTa), TF-IDF sınıflandırıcılarından
(LR, SVM) ve fastText’ten daha yüksek projeler arası ortalama makro-F1 elde eder.</li>
<li><b class="k">AS2/H2:</b> Projeyi-dışarıda-bırak değerlendirmesinde makro-F1, her model için proje içi değerlendirmeden anlamlı
biçimde düşüktür; düşüş dönüştürücülerde TF-IDF modellerinden daha küçüktür.</li>
<li><b class="k">AS3/H3:</b> Başlığa ek olarak issue gövdesini kullanmak makro-F1’i artırır; eğitim kümesi küçüldükçe (%25, %50, %100)
dönüştürücülerin TF-IDF’e üstünlüğü artar.</li>
</ul>
"""

related = f"""
<h2>{sc('II. İlgili Çalışmalar')}</h2>
<p class="ni">Antoniol vd. {C('antoniol')}, rapor metninin tek başına hataları diğer taleplerden %77–82 doğrulukla ayırdığını
göstermiştir. Ticket Tagger {C('tt19')}, {C('tt21')} yeni GitHub issue’larını hata, geliştirme veya soru olarak etiketler; Izadi
vd. {C('izadi')} ince ayarlı RoBERTa {C('roberta')} ile issue amaçlarında yaklaşık %82 doğruluk bildirmiştir. SetFit {C('setfit')},
bir cümle dönüştürücüsünü {C('sbert')} karşıt (contrastive) biçimde ince ayarlar ve gömmeleri üzerinde hafif bir sınıflandırıcı
eğitir; organizatörlerin SetFit baseline’ı proje içinde 0,827 projeler arası ortalama F1’e ulaşır {C('nlbse')}; Colavito vd.
{C('colavito')} görevde az örnekli öğrenmeyi inceler. fastText {C('fasttext')} doğrusal bir n-gram torbası modelidir. Demšar
{C('demsar')} sınıflandırıcı karşılaştırması için parametrik olmayan testleri önerir; Dietterich {C('dietterich')} ve McNemar
{C('mcnemar')} tek test kümesinde eşleştirilmiş testleri tanımlar.</p>
<p><b class="k">Boşluk:</b> yayımlanmış sonuçlar tek protokol (proje içi) kullanır ve eşleştirilmiş istatistiği nadiren raporlar; bu
çalışma iki model ailesini aynı bölmelerde proje içi ve projeler arası değerlendirmeyle karşılaştırır.</p>
"""

method = f"""
<h2>{sc('III. Planlanan Yöntem')}</h2>
<h3>A. Veri ve keşifsel analiz (tamamlandı)</h3>
<p class="ni">NLBSE’24 veri seti {C('nlbse')}, beş projeden (bitcoin, react, vscode, opencv, tensorflow; başlık, gövde, etiket, tarih)
{thou(eda['n_train'] + eda['n_test'])} issue içerir; etiketler hata (bug), özellik (feature) ve soru (question) olup issue’lar
{eda['created_range'][0][:7]} ile {eda['created_range'][1][:7]} arasında açılmıştır. Resmî bölmenin her yarısında proje ve sınıf
başına 100 issue vardır (proje başına 300 eğitim, 300 test); veri tam dengeli olduğundan makro-F1 mikro-F1’e eşittir. Dosyalar
29 Kasım 2026’da resmî depodan indirilmiştir (veri commit’i <span class="mono">4fc95d4</span>); depoda lisans dosyası
bulunmadığından veri yalnızca araştırma amacıyla kullanılır, istenen biçimde atıf yapılır {C('nlbse', 'tt21')} ve yeniden
dağıtılmaz.</p>
<p>Medyan issue {eda['median_title_words']:.0f} başlık ve {eda['median_body_words']:.0f} gövde kelimesi içerir (Şek. 1a);
gövdelerin %{pct(eda['frac_body_over_200_words'], 0)}’i 200 kelimeyi aşar, bu yüzden dönüştürücüler için kırpma önem taşır. İki
projenin en sık 1.000 kelimelik sözlükleri yalnızca {jlo}–{jhi} örtüşür (Jaccard, Şek. 1b); bu durum projeler arası protokolü
gerekçelendirir. Kontroller, eğitim bölmesinde birebir kopyası bulunan {eda['exact_overlap_train_test']} test issue’ı, iki farklı
etiket taşıyan bir metin ve {eda['empty_body_test']} boş gövde ortaya koymuştur; bölme değiştirilmez, bu durumlar dışarıda
bırakılarak duyarlılık analizi yapılacaktır.</p>
<h3>B. Modeller</h3>
<p class="ni"><i>Baseline</i>, anahtar kelime kuralıdır (soru işareti/nasıl-yapılır → soru; hata sözcükleri → hata; aksi hâlde
özellik). Karşılaştırılan beş model başlık ve gövdeyi girdi alır: TF-IDF + lojistik regresyon (LR), TF-IDF + doğrusal SVM,
fastText, SetFit (all-mpnet-base-v2) ve ince ayarlı RoBERTa-base; organizatör şablonları {C('nlbse')} izlenir. Klasik modeller
eğitim bölmesi içinde 5 katlı çapraz doğrulamayla ayarlanır; sinir ağı modelleri şablon varsayılanlarını ve erken durdurma için
eğitim bölmesinin bir doğrulama alt kümesini kullanır. Yarışma kuralları gereği örnekleme veya yeniden dengeleme yapılmaz.</p>
<h3>C. Protokoller ve sızıntı kontrolü</h3>
<p class="ni">(a) <i>Proje içi</i> (resmî): proje başına bir sınıflandırıcı, 300 eğitim → 300 test issue’ı. (b) <i>Projeyi dışarıda
bırak</i>: diğer dört projenin 1.200 eğitim issue’ı ile eğit, dışarıda bırakılan projede test et. (c) <i>Birleşik</i> (referans):
1.500 eğitim issue’ının tamamıyla eğit. Bölmeler ön işlemeden önce sabitlenir, vektörleştiriciler yalnızca eğitim verisine
uydurulur ve test bölmesi her nihai koşuda yalnızca bir kez kullanılır.</p>
<h3>D. Metrikler ve istatistiksel analiz planı</h3>
<p class="ni">Birincil metrik, proje başına makro-F1 ve projeler arası ortalamasıdır (kesinlik, duyarlılık ve sınıf bazlı F1 de
raporlanır). Her yapılandırma beş tohumla (başlatma, yığın sırası, doğrulama bölmesi; eğitim boyutu ablasyonunda alt örnekleme)
koşulur ve ortalama ± standart sapma olarak verilir. Model çiftleri, F1 farkının eşleştirilmiş bootstrap’i (10.000 yeniden
örnekleme) ve proje başına Holm düzeltmeli {C('holm')} tam McNemar testi {C('mcnemar', 'dietterich')} ile karşılaştırılır; tüm
modeller beş proje üzerinde Friedman testi ve Nemenyi kritik farkı {C('demsar')} ile değerlendirilir (güç düşük, bu nedenle
keşifsel). Etki büyüklüğü: Cohen d (eşleştirilmiş) ve Cliff δ; α = 0,05. Ablasyonlar: yalnızca başlık, yalnızca gövde ve
başlık+gövde girdisi; 128/256/512 belirteçte kırpma; eğitim verisinin %25/50/100’ü. Kontrol edilen değişkenler: bölmeler,
tohumlar, yalnızca eğitim bölmesinde ayarlama, yazılım (Python 3.12, scikit-learn 1.9.1, PyTorch) ve donanım (dizüstü CPU;
Colab/Kaggle GPU).</p>
"""

fig1 = """
<figure class="wide"><img src="../figures/fig1_eda_pilot.png">
<figcaption><b>Şek. 1.</b> (a) Projelere göre issue gövde uzunluğu; (b) projeler arasında en sık 1.000 kelimenin Jaccard örtüşmesi;
(c) üç protokolde pilot projeler arası ortalama makro-F1 (hata çubukları: test issue’ları üzerinden %95 bootstrap GA).</figcaption></figure>
"""

pilot = f"""
<h2>{sc('IV. Şimdiye Kadar Yapılanlar')}</h2>
<p class="ni"><b class="k">Tamamlananlar:</b> (1) literatür taraması ve araştırma soruları (Hafta 1–2; 16 kaynak belirlendi, bibliyografik
bilgiler kontrol edildi); (2) veri edinimi, lisans/sürüm notları ve keşifsel analiz (Bölüm III-A); (3) sabit tohumlu, yeniden
üretilebilir kod tabanı (<span class="mono">src/</span>); (4) baseline ile TF-IDF LR/SVM modellerinin üç protokolde <i>pilot</i>
çalışması; hiperparametreler önceden sabitlenmiştir (LR için C = 10, SVM için C = 1). Pilotun test sonuçlarından hiçbir seçim
yapılmamıştır; nihai koşular yalnızca eğitim bölmesinde yeniden ayarlanacaktır.</p>
<p>Tablo I ve Şek. 1c pilotu göstermektedir. Her iki TF-IDF modeli kural tabanlı baseline’ı yaklaşık 30 puan geçer; projeleri
birleştirmek anlamlı bir kazanç sağlamaz (LR: {n1(100 * d_pool['mean'], '+')} puan; {GA(d_pool)}). Projeyi dışarıda bırakmak LR için
{n1(100 * d_lr['mean'])} puan ({GA(d_lr)}), SVM için {n1(100 * d_svm['mean'])} puan kaybettirir; düşüş en çok {short(worst)}’te
({pct(pv.loc[worst, 'within'])} → {pct(pv.loc[worst, 'lopo'])}), en az {short(best)}’te ({pct(pv.loc[best, 'within'])} →
{pct(pv.loc[best, 'lopo'])}) görülür. Bu bulgu TF-IDF modelleri için H2’yi destekler; H1 ve H2’nin dönüştürücü kısmı henüz
sınanmamıştır (organizatörlerin SetFit sonucu proje içinde 0,827 {C('nlbse')}; buradaki TF-IDF + LR {dc(f'{lr_w:.3f}')}).</p>
"""

table1 = f"""
<div class="tw"><div class="tcap"><span class="tn">{sc('Tablo I')}</span>Pilot: test issue’ları üzerinden %95 bootstrap GA ile projeler arası ortalama makro-F1 (%)
(tek deterministik koşu). Fark = proje içi − LOPO.</div>
<table><tr><th>Model</th><th class="c">Proje içi</th><th class="c">Birleşik</th><th class="c">LOPO</th><th class="c">Fark</th></tr>
<tr><td>Kural tabanlı</td><td class="c">{cell('Rule (keywords)', 'within')}</td><td class="c">–</td><td class="c">–</td><td class="c">–</td></tr>
<tr><td>TF-IDF + LR</td><td class="c">{cell('TF-IDF + LR', 'within')}</td><td class="c">{cell('TF-IDF + LR', 'pooled')}</td><td class="c">{cell('TF-IDF + LR', 'lopo')}</td><td class="c">{n1(100 * d_lr['mean'])}</td></tr>
<tr><td>TF-IDF + SVM</td><td class="c">{cell('TF-IDF + SVM', 'within')}</td><td class="c">{cell('TF-IDF + SVM', 'pooled')}</td><td class="c">{cell('TF-IDF + SVM', 'lopo')}</td><td class="c">{n1(100 * d_svm['mean'])}</td></tr></table></div>
"""

status = {"Tamamlandı": "done", "Sürüyor": "prog", "Planlandı": "plan"}
rows = [
    ("1–4", "Literatür, hipotezler, öneri, veri seti, EDA", "Tamamlandı"),
    ("4–5", "Baseline: pilot tamam; ayarlama, fastText, 5 tohum bekliyor", "Sürüyor"),
    ("5–7", "GPU’da SetFit ve RoBERTa; ara rapor (Hafta 7)", "Planlandı"),
    ("7–9", "LOPO koşuları, ablasyonlar, duyarlılık ve istatistiksel analiz", "Planlandı"),
    ("9–14", "Bildiri ve kod yayını (Hafta 12); sunum (Hafta 13–14)", "Planlandı"),
]
table2 = (f"""<div class="tw"><div class="tcap"><span class="tn">{sc('Tablo II')}</span>İş planı ve durum (ders haftaları)</div>
<table><tr><th>Hafta</th><th>Aşama</th><th>Durum</th></tr>""" + "".join(
    f"<tr><td>{w}</td><td>{s}</td><td><span class='{status[st]}'>{st}</span></td></tr>" for w, s, st in rows) + "</table></div>")

nxt = f"""
<h2>{sc('V. Sonraki Adımlar ve Riskler')}</h2>
<p class="ni">Sıradaki işler: LR/SVM’yi çapraz doğrulamayla ayarlamak ve fastText’i eklemek; SetFit ile RoBERTa’yı beş tohumla
koşup ara raporu yazmak; LOPO ve ablasyonları koşmak; istatistik planını olduğu gibi uygulamak ve olumsuz sonuçları da
raporlamak. <b class="k">Riskler:</b> proje başına 300 test issue’ı geniş GA’lara yol açar (birleşik bootstrap ile hafifletilir);
GPU süresi RoBERTa’yı üç tohumla sınırlayabilir (her sonucun yanında belirtilir); etiketler gürültülüdür {C('herzig')}; veri
lisansı belirtilmemiştir; fastText kurulamayabilir (yedek: doğrusal SGD).</p>
<p class="ni small"><b class="k">Veri ve kod erişilebilirliği.</b> Kod ve sonuçlar: <span class="mono">nlbse24-issue-classification/</span>
(<span class="mono">bash run_all.sh</span> EDA’yı, pilotu ve bu PDF’i yeniden üretir).  Veri: resmî
NLBSE’24 deposu {C('nlbse')}; yeniden dağıtılmaz.</p>
"""

# ------------------------------------------------------------------ birleştirme
body_main = intro + related + method + fig1 + pilot + table1 + table2 + nxt
refs_html = "".join(f"<p>{i + 1}. {REFS[k]}</p>" for i, k in enumerate(order))
HEAD = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Araştırma Önerisi — {NAME}</title>
<link rel="stylesheet" href="proposal.css"></head><body>"""
cover_html = HEAD + f"""<section class="cover"><img src="assets/fsmvu_logo.png"><div class="block">
<p>T.C.</p><p>FATİH SULTAN MEHMET VAKIF ÜNİVERSİTESİ</p><p>Lisansüstü Eğitim Enstitüsü</p><p>Yapay Zekâ ve Veri Mühendisliği Bölümü</p>
<p class="gap">VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği</p>
<p>Dönem Projesi – Araştırma Önerisi (Hafta 3): {TITLE}</p>
<p class="gap">{NAME} – {NO}</p>
<p class="gap">Ders Sorumlusu: Dr. Öğr. Üyesi Samet Kaya</p><p>2026–2027 Güz Dönemi</p></div></section></body></html>"""
paper_html = HEAD + f"""<article class="paper"><header class="titleblock">
<h1>{TITLE}</h1>
<div class="author">{NAME} ({NO})</div>
<div class="affil">Yüksek Lisans Programı, Yapay Zekâ ve Veri Mühendisliği — VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği,
2026–2027 Güz — Araştırma önerisi ve ilerleme raporu</div>
<div class="link">Kod, EDA özeti ve pilot sonuçlar: <span class="mono">nlbse24-issue-classification/</span></div></header>
<p class="abstract ni"><i>Özet—</i>{abstract}</p>
<p class="keywords ni"><i>Anahtar Kelimeler—</i>issue raporu sınıflandırma, GitHub, NLBSE’24, projeler arası değerlendirme, dönüştürücü modeller, TF-IDF, SetFit, RoBERTa.</p>
{body_main}
<h2>{sc('Kaynaklar')}</h2><div class="refs">{refs_html}</div>
</article></body></html>"""

out = ROOT / f"Arastirma_Onerisi_NLBSE24_{NO}.pdf"
base = str(ROOT / "report") + "/"
cover = HTML(string=cover_html, base_url=base).render()
paper = HTML(string=paper_html, base_url=base).render()   # ayrı belge -> sayfa numaraları 1'den başlar
cover.copy(cover.pages + paper.pages).write_pdf(out)
print("written", out)
