"""Final paper (Turkish, IEEE two-column): report/build_paper.py -> Makale_NLBSE24_<no>.pdf"""
import re

from facts import (CLASSICAL, ENV, EDA, LEARNED, MODELS, NAMES, PROTO, REPOS, S, SHORT, TRANS, M, best, better,
                   ci_txt, diff_txt, h3_size, p_txt, pair, seeds, val, verdict_h1, verdict_h2, verdict_h3_input, worse)
from lib import NAME, NO, REPO_URL, ROOT, TITLE, Cites, cover, figure, head, num, pct, sc, table, thou, write_pdf
from static_sections import data_and_method, intro, related, setup

C = Cites()
S_main = S["main"]
tb, cb = best(TRANS, "lopo"), best(CLASSICAL, "within")
h1, h1_wins = verdict_h1()
h2a, h2b = verdict_h2()
drops = S["drops"]
inp = verdict_h3_input()
size = h3_size()
errs = S["errors"]
sens = S["sensitivity"]
max_sens = max(abs(sens["values"][f"{m}|{p}"] - S_main[f"{m}|{p}"]["mean"]) for m in MODELS for p in ("within", "lopo"))


def names(ms):
    ms = [NAMES[m] for m in ms]
    return ms[0] if len(ms) == 1 else ", ".join(ms[:-1]) + " ve " + ms[-1]


def star(m):
    n = seeds(m)
    return NAMES[m] + {1: "<sup>†</sup>", 3: "<sup>‡</sup>"}.get(n, "")


# ------------------------------------------------------------------ abstract
h2_txt = "Projeler arası aktarımda tüm öğrenen modeller anlamlı biçimde geriler"
if not h2a:
    h2_txt = "Projeler arası aktarımda modellerin çoğu geriler"
classical_drop = [100 * drops[m]["diff"] for m in CLASSICAL]
trans_drop = ", ".join(f"{NAMES[m]} {pct(drops[m]['diff'])}" for m in TRANS)
abstract = f"""GitHub projelerinde issue raporlarını hata, özellik veya soru olarak etiketlemek emek ister ve etiketli verisi
olmayan yeni depolar yaygındır. Bu çalışmada NLBSE’24 veri setinin 3.000 issue’sunda (beş proje) kural tabanlı bir
baseline, TF-IDF ile lojistik regresyon (LR) ve doğrusal SVM, fastText, SetFit ve RoBERTa üç protokolle karşılaştırılmıştır:
proje içi, birleşik ve projeyi dışarıda bırakma (LOPO). Başarım projeler arası ortalama makro-F1 ile ölçülmüş;
eşleştirilmiş bootstrap güven aralıkları, Holm düzeltmesi ve etki büyüklükleri raporlanmıştır. Proje içinde en iyi klasik
model ({NAMES[cb]}) %{M(cb)}, {", ".join(f"{NAMES[t]} %{M(t)}" for t in TRANS)} elde etmiştir. {h2_txt}: klasik
modellerde kayıp {num(min(classical_drop))}–{num(max(classical_drop))} puan iken dönüştürücülerde daha küçüktür
({trans_drop} puan). LOPO’da en iyi model {NAMES[tb]} olmuştur (%{M(tb, 'lopo')}). Gövde metnini eklemek, yalnız başlığa
göre makro-F1’i belirgin biçimde artırır. Bulgular, etiketli verisi olan bir projede basit TF-IDF modellerinin güçlü bir
seçenek olduğunu, yeni bir projede ise önceden eğitilmiş modellerin tercih edilmesi gerektiğini göstermektedir. Süre
kısıtı nedeniyle dönüştürücüler daha az tohumla koşulmuştur."""
n_words = len(re.sub("<[^>]+>", "", abstract).split())


# ------------------------------------------------------------------ tables
def cell(m, p):
    c = S_main.get(f"{m}|{p}")
    if c is None:
        return "–"
    sd = f" ± {pct(c['std'])}" if c["n_seeds"] > 1 else ""
    return f"{pct(c['mean'])}{sd} {ci_txt(c['ci'])}"


t_main = table("II", "Projeler arası ortalama makro-F1 (%): ortalama ± tohum standart sapması [%95 bootstrap GA]. "
               "<sup>‡</sup>: üç tohum; <sup>†</sup>: tek tohum; diğerleri beş tohum."
               + (" –: süre kısıtı nedeniyle koşulamadı." if any(f"{m}|pooled" not in S_main for m in MODELS) else ""),
               ["Model", "Proje içi", "Birleşik", "LOPO"],
               [[star(m), cell(m, "within"), cell(m, "pooled"), cell(m, "lopo")] for m in MODELS], cls="wide")

pairs_rows = []
for i, a in enumerate(LEARNED):
    for b in LEARNED[i + 1:]:
        row = [f"{NAMES[b]} − {NAMES[a]}"]
        for proto in ("within", "lopo"):
            d = pair(b, a, proto)
            row += [f"{pct(d['diff'], 1, True)} {ci_txt(d['ci'])}", "&lt;0,001" if d["p_holm"] < 0.001 else num(d["p_holm"], 3),
                    num(d["cohen_d"], 2), num(d["cliffs_delta"], 2)]
        pairs_rows.append(row)
t_pairs = table("III", "Eşleştirilmiş model karşılaştırmaları. Δ: makro-F1 farkı (puan) ve %95 GA; p: Holm düzeltmeli "
                "bootstrap; d: Cohen (proje ortalamaları); δ: Cliff (proje×tohum).",
                ["Fark", "Δ proje içi", "p", "d", "δ", "Δ LOPO", "p", "d", "δ"], pairs_rows, cls="wide")

CLS = ("bug", "feature", "question")
t_class = table("IV", "Sınıf bazında F1 (%), proje ve tohum ortalaması.",
                ["Model", "İçi: hata", "özellik", "soru", "LOPO: hata", "özellik", "soru"],
                [[NAMES[m]] + [pct(S_main[f"{m}|{p}"]["per_class"][c]["f1"]) for p in ("within", "lopo") for c in CLS]
                 for m in MODELS], cls="wide")

t_drop = table("V", "H2: proje içi − LOPO kaybı (puan).", ["Model", "Kayıp", "%95 GA", "p<sub>Holm</sub>", "d", "δ"],
               [[NAMES[m], pct(d["diff"]), ci_txt(d["ci"]), "&lt;0,001" if d["p_holm"] < 0.001 else num(d["p_holm"], 3),
                 num(d["cohen_d"], 2), num(d["cliffs_delta"], 2)] for m, d in drops.items()])

ab = S["ablations"]
def av(m, f, l):
    e = ab.get(f"{m}|{f}|{l}")
    return pct(e["mean"]) + ("<sup>†</sup>" if e["n_seeds"] == 1 else "") if e else "–"


t_abl = table("VI", "Ablasyonlar, proje içi makro-F1 (%). <sup>†</sup>: tek tohum; –: koşulmadı (süre kısıtı).",
              ["Model", "başlık", "gövde", "ikisi", "%25", "%50", "%100"],
              [[NAMES[m], av(m, "input", "title"), av(m, "input", "body"), av(m, "input", "both"), av(m, "frac", "0.25"),
                av(m, "frac", "0.5"), av(m, "frac", "1.0")] for m in LEARNED])

cost = S["cost"]
def sec(x):
    return num(x, 1) if x < 100 else num(x, 0)


t_cost = table("VII", "Maliyet (medyan): proje başına eğitim süresi (sn; CV dâhil) ve issue başına çıkarım (ms).",
               ["Model", "Eğitim içi", "Eğitim LOPO", "Çıkarım"],
               [[NAMES[m], sec(cost[m]["within"]["train_s"]), sec(cost[m]["lopo"]["train_s"]),
                 num(cost[m]["within"]["ms_per_issue"], 2)] for m in LEARNED])

# ------------------------------------------------------------------ results text
rule_gap = min(val(m) for m in LEARNED) - val("rule")
h1_lines = []
for t in TRANS:
    parts = "; ".join(f"{NAMES[c]}: {diff_txt(t, c, 'within')}" for c in CLASSICAL)
    h1_lines.append(f"{NAMES[t]} %{M(t)} makro-F1 elde etmiştir ({parts}).")
mc_within = sum(v for k, v in S["mcnemar"].items() if k.startswith("within"))
mc_total = len(LEARNED) * (len(LEARNED) - 1) // 2 * len(REPOS)
fr = S["friedman"]


def fried(proto):
    f = fr[proto]
    top = min(f["mean_rank"], key=f["mean_rank"].get)
    far = [NAMES[m] for m in f["models"] if f["mean_rank"][m] - f["mean_rank"][top] > f["cd"]]
    return (f"{PROTO[proto]} için χ² = {num(f['chi2'], 1)}, {p_txt(f['p'])}; en iyi ortalama sıra {NAMES[top]} "
            f"({num(f['mean_rank'][top], 1)}), kritik fark {num(f['cd'], 2)} ile ondan ayrılan: "
            f"{', '.join(far) if far else 'yok'}")


h1_detail = "; ".join(
    f"{NAMES[t]} " + (f"yalnızca {names(w)} modelini anlamlı biçimde geçmiştir" if w and len(w) < len(CLASSICAL)
                      else "klasik modellerin tümünü anlamlı biçimde geçmiştir" if w
                      else "hiçbir klasik modeli anlamlı biçimde geçememiştir")
    for t, w in h1_wins.items())

res_h1 = f"""
<h2>{sc('V. Bulgular')}</h2>
<h3>A. AS1: Proje içi karşılaştırma</h3>
<p class="ni">Tablo II ve Şek. 3 ana sonuçları verir. Öğrenen tüm modeller kural tabanlı baseline’ı (%{M('rule')}) en az
{num(rule_gap)} puan geçer. Klasik modeller içinde en yüksek değer {NAMES[cb]} ile %{M(cb)}’dir. {' '.join(h1_lines)}
<b>H1 {h1}</b>: {h1_detail}. Beş proje × model çifti üzerindeki {mc_total} kesin McNemar testinden yalnızca {mc_within} tanesi Holm
düzeltmesinden sonra anlamlıdır (Tablo III). Keşifsel Friedman testi: {fried('within')}.</p>
"""

lopo_order = sorted(MODELS, key=lambda m: -val(m, "lopo"))
did_txt = []
for t in TRANS:
    d1, d2 = S["drop_difference"][f"{t}|lr"], S["drop_difference"][f"{t}|svm"]
    did_txt.append(f"{NAMES[t]} için kayıp farkı LR’ye göre {pct(d1['diff'], 1, True)} puan {ci_txt(d1['ci'])}, "
                   f"SVM’ye göre {pct(d2['diff'], 1, True)} puan {ci_txt(d2['ci'])}")
lr_w, lr_l = S_main["lr|within"]["per_repo"], S_main["lr|lopo"]["per_repo"]
worst = max(REPOS, key=lambda r: lr_w[r] - lr_l[r])
least = min(REPOS, key=lambda r: lr_w[r] - lr_l[r])
neg = [(m, r) for m in TRANS for r in REPOS if S_main[f"{m}|lopo"]["per_repo"][r] > S_main[f"{m}|within"]["per_repo"][r]]
neg_txt = ""
if neg:
    neg_txt = (" Dönüştürücülerde bazı projelerde LOPO sonucu proje içi sonucu aşmaktadır ("
               + ", ".join(f"{NAMES[m]}/{SHORT[r]}" for m, r in neg)
               + "); 1.200 issue’lık farklı proje verisi, 300 issue’lık aynı proje verisinden daha yararlı olabilmektedir.")
gain_txt = "; ".join(f"{NAMES[m]} {pct(g['diff'], 1, True)} puan {ci_txt(g['ci'])}" for m, g in S["pooled_gain"].items())
h2_word = "desteklenmiştir" if h2a and all(h2b.values()) else ("kısmen desteklenmiştir" if h2a or any(h2b.values()) else "desteklenmemiştir")

edge = [f"{NAMES[t]}–{NAMES[c]}" for t in TRANS for c in ("lr", "svm") if -0.0005 < S["drop_difference"][f"{t}|{c}"]["ci"][1] < 0]
border = f"; {', '.join(edge)} farkının güven aralığı sıfıra çok yakındır, yani bu kanıt zayıftır" if edge else ""

res_h2 = f"""
<h3>B. AS2: Görülmemiş projeye aktarım</h3>
<p class="ni">LOPO protokolünde sıralama değişir: {', '.join(f"{NAMES[m]} %{M(m, 'lopo')}" for m in lopo_order)}. Öğrenen
modellerin proje içi → LOPO kaybı Tablo V’tedir; {"tümü Holm düzeltmesinden sonra anlamlıdır" if h2a else "hepsi anlamlı değildir"}.
{'; '.join(did_txt)} (negatif değer daha küçük kayıp demektir){border}. <b>H2 {h2_word}.</b> Kural tabanlı yöntem eğitim verisi
kullanmadığından üç protokolde aynıdır ve H2’nin kapsamı dışındadır. LR’de en büyük kayıp {SHORT[worst]}
({pct(lr_w[worst])} → {pct(lr_l[worst])}), en küçük kayıp {SHORT[least]} ({pct(lr_w[least])} → {pct(lr_l[least])})
projesindedir (Şek. 4).{neg_txt}</p>
<p>Birleşik protokolde proje içine göre kazanç: {gain_txt}. LOPO’da {NAMES[tb]} ile {NAMES[cb]} arasındaki fark
{diff_txt(tb, cb, 'lopo')}. Keşifsel Friedman testi: {fried('lopo')}.</p>
<p>Sınıf bazında (Tablo IV, Şek. 6) LOPO’da TF-IDF + LR’nin hata F1’i {pct(S_main['lr|within']['per_class']['bug']['f1'])}’den
{pct(S_main['lr|lopo']['per_class']['bug']['f1'])}’ye, soru F1’i {pct(S_main['lr|within']['per_class']['question']['f1'])}’den
{pct(S_main['lr|lopo']['per_class']['question']['f1'])}’ye düşer; özellik istekleri daha kolay aktarılır
({pct(S_main['lr|lopo']['per_class']['feature']['f1'])}). Bu, istek dilinin (“add”, “support” gibi) projeden bağımsız
olmasıyla uyumlu bir yorumdur, ancak ayrıca sınanmamıştır.</p>
"""

title_gain = [100 * inp[m]["title"]["diff"] for m in CLASSICAL]
body_bits = "; ".join(f"{NAMES[m]} {pct(inp[m]['body']['diff'], 1, True)} puan {ci_txt(inp[m]['body']['ci'])}" for m in CLASSICAL)
size_txt, size_word = "", "sınanamamıştır"
if size:
    key = sorted(size)[0]
    bits, results = [], []
    for k, e in size.items():
        t, c = k.split("|")
        ch = e["change_25_vs_100"]
        results.append(ch["diff"] > 0 and ch["ci"][0] > 0)
        bits.append(f"{NAMES[t]} − {NAMES[c]}: %25 veride {pct(e['0.25']['diff'], 1, True)}, %100 veride "
                    f"{pct(e['1.0']['diff'], 1, True)} puan (değişim {pct(ch['diff'], 1, True)}, %95 GA {ci_txt(ch['ci'])})")
    size_word = "desteklenmiştir" if all(results) else ("kısmen desteklenmiştir" if any(results) else "desteklenmemiştir")
    size_txt = (f"Eğitim verisi %25’e indirildiğinde dönüştürücü üstünlüğünün artıp artmadığı tek tohumluk RoBERTa "
                f"koşusuyla sınanmıştır. {'; '.join(bits)}. H3’ün bu kısmı <b>{size_word}</b>. Bu sonuç dikkatle okunmalıdır: "
                f"%25’te proje başına 75 eğitim issue’ı kalır ve sabit devir/yığın ayarıyla RoBERTa çok az güncelleme adımı "
                f"görür; dolayısıyla bulgu modelin az örnekli kapasitesinden çok bu eğitim ayarını yansıtıyor olabilir. "
                f"Az örnek için tasarlanan SetFit bu koşulda denenmemiştir.")
else:
    size_txt = "Dönüştürücülerde eğitim oranı ablasyonu koşulamadığından H3’ün ikinci kısmı <b>sınanamamıştır</b>."
frac25 = [100 * (ab[f"{m}|frac|1.0"]["mean"] - ab[f"{m}|frac|0.25"]["mean"]) for m in CLASSICAL]

res_h3 = f"""
<h3>C. AS3: Girdi alanı ve eğitim verisi miktarı</h3>
<p class="ni">Gövdeyi başlığa eklemek klasik modellerde makro-F1’i {num(min(title_gain))}–{num(max(title_gain))} puan
artırır (tümünde p &lt; 0,001; Tablo VI, Şek. 5). Yalnız gövdeye göre başlığın ek katkısı ise küçüktür: {body_bits}. Buna
göre H3’ün girdiyle ilgili kısmı klasik modellerde desteklenmektedir; bu testler çoklu karşılaştırma için düzeltilmemiştir
ve dönüştürücülerde denenmemiştir. Eğitim verisinin dörtte birine inildiğinde klasik modeller
{num(min(frac25))}–{num(max(frac25))} puan kaybeder. {size_txt}</p>
<h3>D. Maliyet, duyarlılık ve hata analizi</h3>
<p class="ni">{NAMES[cb]} proje başına {sec(cost[cb]['within']['train_s'])} sn’de eğitilirken
{'; '.join(f"{NAMES[t]} {sec(cost[t]['within']['train_s'])} sn" for t in TRANS)} gerektirir; çıkarımda dönüştürücüler issue başına
{', '.join(num(cost[t]['within']['ms_per_issue'], 1) for t in TRANS)} ms harcar (Tablo VII, Şek. 7). Sorunlu {sens['n_removed']}
test issue’ı (eğitim kopyası, çelişkili etiket veya boş gövde) çıkarıldığında hiçbir ana sonuç
{num(100 * max_sens)} puandan fazla değişmez. Proje içi protokolde öğrenen tüm modellerin (tohum çoğunluğuyla) birlikte yanlış
sınıfladığı {errs['all_models_wrong']} issue vardır: {errs['by_class']['question']} soru, {errs['by_class']['bug']} hata,
{errs['by_class']['feature']} özellik. Gerçek sınıfı soru olanların çoğu özellik ya da hata sanılmaktadır. Elle etiket
denetimi yapılmadığından bu hataların ne kadarının etiket gürültüsünden {C('herzig')} kaynaklandığı bilinmemektedir;
liste <span class="mono">results/tables/errors_all_models_wrong.csv</span> dosyasındadır.</p>
"""

# ------------------------------------------------------------------ discussion
setfit_note = ""
if "setfit" in TRANS:
    setfit_note = (f" Buradaki SetFit değeri (%{M('setfit')}) karşıt çift sayısını yirmide birine indiren ayarla ve tek "
                   f"tohumla elde edildiğinden organizatör sonucuyla doğrudan karşılaştırılmamalıdır.")
disc = f"""
<h2>{sc('VI. Tartışma')}</h2>
<h3>A. Araştırma sorularına yanıtlar</h3>
<p class="ni"><b class="k">AS1:</b> Proje başına 300 issue ile dönüştürücülerin klasik modellere üstünlüğü için H1
{h1}. <b class="k">AS2:</b> Proje içi başarım yeni bir depodaki başarımı olduğundan yüksek gösterir; önceden eğitilmiş
modeller bu kayıptan daha az etkilenir (H2 {h2_word}). <b class="k">AS3:</b> Gövde metni kullanılmalıdır; eğitim verisi
azaldığında dönüştürücü üstünlüğünün artacağı iddiası {size_word}.</p>
<h3>B. Literatürle karşılaştırma</h3>
<p class="ni">NLBSE’24 organizatörleri SetFit için proje içinde 0,827 bildirmektedir {C('nlbse')}; buradaki proje içi
sonuçlar bunun altındadır (en iyisi %{M(best(LEARNED))}).{setfit_note} LOPO’daki büyük kayıp, projeler arası hata tahmininde
gözlenen aktarım sorunuyla {C('zimmermann')} aynı yöndedir. TF-IDF modellerinin proje içinde güçlü kalması, genel amaçlı
modellerin yazılım mühendisliği metnini her zaman iyi temsil etmediği bulgusuyla {C('vdmosel')} çelişmez. Olası açıklamalar
(küçük eğitim kümesi, doğrulama için ayrılan %15, 256 belirteçte kırpma, ayar araması yapılmaması) bu çalışmada ayrı ayrı
sınanmamıştır.</p>
<h3>C. Geçerlilik tehditleri</h3>
<p class="ni"><b class="k">İç geçerlilik.</b> Klasik modeller çapraz doğrulamayla ayarlanırken dönüştürücüler sabit
hiperparametrelerle koşulmuştur; bu klasik modeller lehine bir asimetri olabilir. RoBERTa’nın bırakılan ilk ayarının bir
koşusu test issue’larında puanlanmıştır. Tohum ve ablasyon sayısı, ara sonuçlar görüldükten sonra süre nedeniyle
azaltılmıştır. Öneri aşamasındaki pilot da test bölmesini kullanmıştır (sabit hiperparametrelerle, seçim yapılmadan).</p>
<p><b class="k">Dış geçerlilik.</b> Yalnızca beş büyük ve popüler proje, İngilizce metin ve sınıf başına dengeli veri
incelenmiştir; gerçek issue akışları dengesizdir.</p>
<p><b class="k">Yapı geçerliliği.</b> Etiketler bakımcıların uygulamasını yansıtır ve gürültülü olabilir {C('herzig')}.
Makro-F1 sınıfları eşit ağırlıkla sayar; hataların maliyetini ölçmez.</p>
<p><b class="k">Sonuç geçerliliği.</b> Beş proje ile Friedman ve Wilcoxon testlerinin gücü düşüktür (beş çiftle iki
yönlü Wilcoxon en küçük p = 0,0625). Bootstrap test issue’larının örnekleme belirsizliğini kapsar, eğitim
rastgeleliğini yalnızca tohum ortalamasıyla yansıtır; {", ".join(f"{NAMES[t]} {seeds(t)} tohumla" for t in TRANS)}
koşulmuştur.</p>
<h3>D. Olumsuz sonuçlar ve pratik öneri</h3>
<p class="ni">Beklenenin aksine {"RoBERTa proje içinde " + NAMES[cb] + " modelini geçememiştir" if not better('roberta', cb, 'within') else "bazı farklar küçük kalmıştır"};
birleşik eğitim klasik modellerde yalnızca sınırlı kazanç sağlar; fastText LOPO’da öğrenen modellerin
{"en zayıfıdır" if min(LEARNED, key=lambda m: val(m, 'lopo')) == 'fasttext' else "en güçlüsü değildir"}. Pratikte: projenin
kendi etiketli verisi varsa önce TF-IDF + LR denenmelidir (ucuz ve rekabetçi); etiketli verisi olmayan yeni bir depo için
{NAMES[tb]} tercih edilmeli ve başarımın %{M(tb, 'lopo')} düzeyinde kalacağı hesaba katılmalıdır.</p>
"""

concl = f"""
<h2>{sc('VII. Sonuç ve Gelecek Çalışmalar')}</h2>
<p class="ni">NLBSE’24 verisinde altı yöntem üç protokolle karşılaştırılmıştır. Proje içi sonuçlar, yöntemlerin görülmemiş bir
projedeki davranışını iyi yansıtmamaktadır: klasik modeller {num(min(classical_drop))}–{num(max(classical_drop))} puan
kaybederken dönüştürücüler daha dayanıklıdır. Bu nedenle issue sınıflandırma araçları yalnız proje içi protokolle değil,
LOPO ile de raporlanmalıdır. Gelecek çalışmalar: eksik dönüştürücü tohum ve ablasyonlarının tamamlanması; dönüştürücüler
için doğrulama kümesinde hiperparametre araması; yazılım mühendisliğine özgü ön eğitimli modeller {C('vdmosel')}; yeni
projeden az sayıda etiketli örnekle uyarlama; etiket gürültüsünün elle denetlenmesi.</p>
<p><b class="k">Veri ve kod erişilebilirliği.</b> Kod, tüm koşuların tahminleri, tablolar ve şekiller herkese açık depodadır:
<a href="{REPO_URL}">{REPO_URL}</a>. <span class="mono">bash run_all.sh</span> tabloları, şekilleri ve
belgeleri kayıtlı koşulardan yeniden üretir; <span class="mono">bash run_experiments.sh</span> planlanan deneylerin tümünü
koşar. Veri resmî NLBSE’24 deposundan {C('nlbse')} indirilir ve yeniden dağıtılmaz.</p>
<p><b class="k">YZ kullanım beyanı.</b> Üretken bir YZ asistanı (Claude, Anthropic); deney ve analiz kodunun yazılmasında ve
çalıştırılmasında, tablo ve şekillerin üretilmesinde, makale metninin taslağının yazılmasında, dil düzeltmesinde ve
bibliyografik bilgilerin kontrolünde kullanılmıştır. Sayılar depodaki betiklerin çıktısıdır. İçeriğin sorumluluğu yazara
aittir; YZ aracı yazar değildir.</p>
"""


def build():
    front = f"""<div class="titleblock"><h1>{TITLE}</h1><div class="author">{NAME} – {NO}</div>
<div class="affil">Yapay Zekâ ve Veri Mühendisliği Bölümü, Lisansüstü Eğitim Enstitüsü<br>Fatih Sultan Mehmet Vakıf Üniversitesi, İstanbul</div>
<div class="link">Kod ve sonuçlar: <a href="{REPO_URL}">{REPO_URL}</a></div></div>
<p class="abstract"><i>Özet</i>—{abstract}</p>
<p class="keywords"><i>Anahtar Kelimeler</i>—issue sınıflandırma, projeler arası aktarım, TF-IDF, RoBERTa, SetFit, makro-F1</p>"""
    body = (front + intro(C) + related(C) + data_and_method(C, EDA)
            + figure("fig1_veri", 1, "Veri seti: (a) gövde uzunluğu dağılımı, (b) sınıfa göre kod bloğu oranı, (c) projeler arası sözlük örtüşmesi.", wide=True)
            + figure("fig2_protokoller", 2, "Değerlendirme protokolleri.")
            + setup(C, ENV) + res_h1
            + t_main + figure("fig3_ana_sonuclar", 3, "Üç protokolde projeler arası ortalama makro-F1 ve %95 güven aralıkları.")
            + t_pairs + res_h2
            + figure("fig4_projeler", 4, "Proje bazında makro-F1 (%): (a) proje içi, (b) LOPO, (c) kayıp.", wide=True)
            + t_class + t_drop
            + res_h3 + t_abl
            + figure("fig5_ablasyon", 5, "Ablasyonlar (ortalama ± tohum standart sapması).", wide=True)
            + figure("fig6_karisiklik", 6, "Satır-normalize karışıklık matrisleri (%).", wide=True)
            + t_cost + figure("fig7_maliyet", 7, "Proje içi başarım ve eğitim süresi.")
            + disc + concl)
    refs = f"<h2>{sc('Kaynaklar')}</h2><div class='refs'>{C.html()}</div>"
    html = head(TITLE) + f"<div class='paper'>{body}{refs}</div></body></html>"
    pages = write_pdf(ROOT / f"Makale_NLBSE24_{NO}.pdf", cover(TITLE, "Final Makalesi"), html)
    print("abstract words:", n_words, "| references:", len(C.order), "| pages:", pages)


if __name__ == "__main__":
    build()
