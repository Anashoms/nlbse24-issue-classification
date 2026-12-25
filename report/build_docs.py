"""Interim report and project guide (Turkish PDFs) built from results/summary.json."""
from facts import (CLASSICAL, LEARNED, MODELS, NAMES, S, TRANS, M, best, h1_word, h2_word, h3_input_word,
                   h3_size_word, seeds)
from lib import NAME, NO, ROOT, TITLE, cover, head, num, sc, table, write_pdf

tb, cb = best(TRANS, "lopo"), best(CLASSICAL, "within")


def h(n, text):
    return f"<h2>{sc(n + '. ' + text)}</h2>"


def document(out, title, subtitle, body):
    front = f"""<div class="titleblock"><h1>{title}</h1><div class="author">{NAME} – {NO}</div>
<div class="affil">{TITLE}</div></div>"""
    write_pdf(ROOT / out, cover(TITLE, subtitle), head(title) + f"<div class='paper single'>{front}{body}</div></body></html>")


def interim():
    first = table("I", "Pilot: ortalama makro-F1 (%), sabit hiperparametre, tek koşu.",
                  ["Model", "İçi", "Birleşik", "LOPO"],
                  [["Kural tabanlı", "45,3", "45,3", "45,3"], ["TF-IDF + LR", "75,4", "76,6", "59,7"],
                   ["TF-IDF + SVM", "75,0", "76,3", "61,0"]])
    body = (h("I", "İlk sonuçlar") + """<p class="ni">Veri indirildi (sabit commit, SHA-256), keşifsel analiz yapıldı ve
kural tabanlı baseline ile TF-IDF LR/SVM üç protokolde pilot olarak koşuldu. TF-IDF modelleri baseline’ı yaklaşık 30 puan
geçmiş, projeyi dışarıda bırakma (LOPO) yaklaşık 15 puanlık kayıp yaratmıştır.</p>""" + first
            + h("II", "Karşılaşılan sorunlar") + """<ul class="rq">
<li><b class="k">RoBERTa öğrenemedi:</b> ilk ayar (5·10<sup>−5</sup>, ısınmasız, erken durdurma) 3 devirde durdu. Sorun bir
projenin eğitim/doğrulama bölmesinde incelendi; 2·10<sup>−5</sup>, %10 ısınma ve sabit devir sayısı seçildi.</li>
<li><b class="k">fastText ıraksaması:</b> yüksek öğrenme oranında NaN; ızgara düşürüldü.</li>
<li><b class="k">Bellek:</b> SetFit 512 belirteçte GPU belleğine sığmadı.</li>
<li><b class="k">Yazılım sürümleri:</b> pandas 3 ve NumPy 2 ile iki uyumsuzluk kodda giderildi.</li>
<li><b class="k">Süre:</b> yerel GPU’da dönüştürücü planının tamamı teslim tarihine sığmadı.</li>
</ul>""" + h("III", "Plan değişiklikleri") + f"""<p class="ni">SetFit num_iterations 20 yerine 1; şablon metin temizliği
uygulanmadı; Colab yerine yerel makine kullanıldı; {', '.join(f"{NAMES[t]} {seeds(t)} tohum" for t in TRANS)} ile koşuldu;
dönüştürücülerde girdi ve kırpma ablasyonları yapılmadı. Araştırma soruları ve hipotezler değiştirilmedi.</p>"""
            + h("IV", "Durum") + f"""<p class="ni">Rapor hazırlandığı anda ana deneyler ve istatistiksel analiz
tamamlanmıştır ({S['n_runs']} koşu). Ayrıntılı sonuçlar final makalesindedir.</p>""")
    document(f"Ara_Rapor_NLBSE24_{NO}.pdf", "Ara Rapor", "Ara Rapor", body)


def guide():
    files = table("I", "Teslim edilen dosyalar.", ["Dosya", "İçerik"], [
        [f"Makale_NLBSE24_{NO}.pdf", "final makalesi (IEEE, iki sütun)"],
        [f"Arastirma_Onerisi_NLBSE24_{NO}.pdf", "araştırma önerisi"],
        [f"Ara_Rapor_NLBSE24_{NO}.pdf", "ara rapor"],
        [f"Sunum_NLBSE24_{NO}.pptx", "sunum (konuşmacı notlarıyla)"],
        [f"Proje_Rehberi_NLBSE24_{NO}.pdf", "bu belge"],
        ["README.md", "kurulum ve çalıştırma"],
        ["requirements.txt", "paket sürümleri"],
        ["run_all.sh", "analiz, şekil ve belgeleri üretir"],
        ["run_experiments.sh", "planlanan tüm eğitimler"],
    ], align="ll", cls="wide")
    code = table("II", "Kaynak kod (src/) ve rapor kodu (report/).", ["Dosya", "Görevi"], [
        ["src/download_data.py", "veriyi resmî depodan indirir ve doğrular"],
        ["src/data.py", "veriyi okur; başlık ve gövdeyi birleştirir"],
        ["src/eda.py", "keşifsel analiz"],
        ["src/baseline_rule.py", "kural tabanlı sınıflandırıcı"],
        ["src/baseline.py, pilot_figures.py", "öneri aşamasındaki pilot"],
        ["src/common.py", "bölmeler, tohumlar, koşu planı, kayıt"],
        ["src/classical.py", "LR, SVM, fastText eğitimi (5 katlı CV)"],
        ["src/neural.py", "RoBERTa ve SetFit eğitimi"],
        ["src/run_reduced.py", "süre nedeniyle küçültülen dönüştürücü planı"],
        ["src/analyze.py", "tablolar ve istatistiksel testler"],
        ["src/make_figures.py", "makale şekilleri"],
        ["report/*.py, proposal.css", "PDF ve sunum üretimi"],
    ], align="ll", cls="wide")
    out = table("III", "Sonuç klasörleri.", ["Klasör", "İçerik"], [
        ["results/runs/", "her koşunun ayarı, tahminleri, süresi (JSON satırları)"],
        ["results/tables/", "CSV tablolar (ana sonuç, testler, ablasyon, maliyet, hatalar)"],
        ["results/summary.json", "raporlardaki tüm sayılar"],
        ["results/logs/", "eğitim kayıtları"],
        ["results/experiment_log.md", "deney günlüğü"],
        ["figures/", "şekiller (PNG ve PDF)"],
        ["docs/", "literatür notları"],
    ], align="ll", cls="wide")
    main = table("IV", "Ana sonuçlar: ortalama makro-F1 (%).", ["Model", "Tohum", "Proje içi", "LOPO"],
                 [[NAMES[m], str(seeds(m)), M(m), M(m, "lopo")] for m in MODELS], cls="wide")
    body = (h("I", "Proje nedir?") + """<p class="ni">GitHub issue raporlarını <i>bug</i> (hata), <i>feature</i> (özellik) veya
<i>question</i> (soru) olarak sınıflandıran modelleri karşılaştırır. Veri: NLBSE’24 (5 proje, 3.000 issue; 1.500 eğitim,
1.500 test). Asıl soru: bir model, eğitimde hiç görmediği bir projede ne kadar başarılıdır?</p>
<p><b class="k">Üç deney biçimi.</b> Proje içi: aynı projeden öğren, aynı projede sına. Birleşik: beş projenin hepsinden
öğren. LOPO: dört projeden öğren, beşincide sına.</p>
<p><b class="k">Makro-F1</b> üç sınıfın F1 değerlerinin ortalamasıdır; her sınıf eşit ağırlık taşır.</p>"""
            + h("II", "Dosyalar") + files + code + out
            + h("III", "Nasıl çalıştırılır?") + """<p class="ni">Python 3.12 gerekir. Proje klasöründe:</p>
<p class="ni mono">python -m venv .venv<br>source .venv/bin/activate<br>pip install -r requirements.txt<br>bash run_all.sh</p>
<p class="ni"><span class="mono">run_all.sh</span> kayıtlı koşulardan sonuçları ve belgeleri üretir (dakikalar).
Modelleri yeniden eğitmek için <span class="mono">bash run_experiments.sh</span> kullanılır (Apple M4’te saatler sürer;
biten koşular atlanır). PDF üretimi için pango (<span class="mono">brew install pango</span>) ve macOS sistem yazı tipleri
gerekir.</p>"""
            + h("IV", "Ne bulduk?") + main + f"""<ul class="rq">
<li><b class="k">H1</b> (dönüştürücüler proje içinde üstün): {h1_word()}.</li>
<li><b class="k">H2</b> (yeni projede herkes geriler, dönüştürücü daha az): {h2_word()}.</li>
<li><b class="k">H3</b> gövde metni yararlı: {h3_input_word()}; veri azaldıkça dönüştürücü üstünlüğü büyür: {h3_size_word()} (tek tohumluk RoBERTa koşusu, sabit eğitim ayarı).</li>
</ul>
<p class="ni">Pratik sonuç: projenin etiketli verisi varsa {NAMES[cb]} (%{M(cb)}) ucuz ve güçlüdür; yeni bir projede
{NAMES[tb]} daha iyidir (%{M(tb, 'lopo')}).</p>"""
            + h("V", "Sunumda sorulabilecekler") + f"""
<p class="ni"><b class="k">Neden makro-F1?</b> Sınıfların hepsi eşit önemde; yarışmanın da kullandığı ölçü ailesidir.</p>
<p><b class="k">Veri sızıntısını nasıl önledin?</b> Resmî bölmeler sabit; TF-IDF sözlüğü yalnızca eğitimden öğrenildi;
test ile hiperparametre seçilmedi; eğitimde kopyası olan test issue’ları için duyarlılık analizi yapıldı.</p>
<p><b class="k">Bootstrap nedir?</b> Test issue’larını yerine koyarak 10.000 kez yeniden örnekleyip farkın ne kadar
oynadığını ölçmek; güven aralığı buradan gelir.</p>
<p><b class="k">Holm düzeltmesi neden?</b> Çok sayıda test yapılınca tesadüfen anlamlı sonuç çıkma olasılığı artar; Holm bunu
sınırlar.</p>
<p><b class="k">Eksik ne kaldı?</b> {', '.join(f"{NAMES[t]} {seeds(t)} tohumla" for t in TRANS)} koşuldu; dönüştürücülerde
girdi ve kırpma ablasyonları yok; etiket hataları elle incelenmedi.</p>""")
    document(f"Proje_Rehberi_NLBSE24_{NO}.pdf", "Proje Rehberi", "Proje Rehberi", body)


if __name__ == "__main__":
    interim()
    guide()
