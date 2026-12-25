"""Presentation (Turkish, ~10 minutes) built from results/summary.json -> Sunum_NLBSE24_<no>.pptx"""
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

from facts import (CLASSICAL, EDA, LEARNED, MODELS, NAMES, S, TRANS, M, best, h1_word, h2_word, h3_input_word,
                   h3_size_word, seeds, val)
from lib import NAME, NO, ROOT, TITLE, num, pct

NAVY, TEAL, AMBER, INK, MUTED, TINT, WHITE = (RGBColor.from_string(h) for h in
                                              ("0F2A43", "0D9488", "D97706", "1F2937", "64748B", "F1F5F9", "FFFFFF"))
tb, cb = best(TRANS, "lopo"), best(CLASSICAL, "within")
drops = S["drops"]
cl_drop = [100 * drops[m]["diff"] for m in CLASSICAL]


def style(run, size, color=INK, bold=False):
    run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Arial"
    run.font.color.rgb = color


def text(slide, x, y, w, h, paras, size=18, color=INK, anchor=MSO_ANCHOR.TOP, gap=8):
    """paras: list of str or (str, dict(size=, color=, bold=))."""
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    for i, p in enumerate(paras):
        s, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        run = para.add_run()
        run.text = s
        style(run, o.get("size", size), o.get("color", color), o.get("bold", False))


def card(slide, x, y, w, h, big, label, color=TEAL):
    box = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = TINT
    box.line.fill.background()
    box.shadow.inherit = False
    text(slide, x + 0.15, y + 0.15, w - 0.3, 0.85, [(big, dict(size=38, color=color, bold=True))])
    text(slide, x + 0.15, y + 1.05, w - 0.3, h - 1.15, [label], size=14, color=MUTED)


def picture(slide, name, x, y, max_w, max_h):
    pic = slide.shapes.add_picture(str(ROOT / "figures" / f"{name}.png"), Inches(x), Inches(y))
    k = min(Inches(max_w) / pic.width, Inches(max_h) / pic.height)
    pic.width, pic.height = int(pic.width * k), int(pic.height * k)
    pic.left = Inches(x) + (Inches(max_w) - pic.width) // 2


def table(slide, x, y, w, rows, widths, size=15):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.45 * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
            c.text = ""
            run = c.text_frame.paragraphs[0].add_run()
            run.text = v
            style(run, size, WHITE if i == 0 else INK, i == 0)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def slide(title, notes):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    ph = s.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9)
    ph.text = title
    p = ph.text_frame.paragraphs[0]
    p.alignment = 1
    style(p.runs[0], 30, NAVY, True)
    s.notes_slide.notes_text_frame.text = notes
    return s


def build():
    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = NAVY
    text(s, 1.0, 1.4, 11.3, 2.4, [(TITLE, dict(size=36, color=WHITE, bold=True))], anchor=MSO_ANCHOR.BOTTOM)
    text(s, 1.0, 4.3, 11.3, 2.4, [(f"{NAME} – {NO}", dict(size=22, color=WHITE, bold=True)),
                                  "VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği",
                                  "Fatih Sultan Mehmet Vakıf Üniversitesi",
                                  "Ders Sorumlusu: Dr. Öğr. Üyesi Samet Kaya · 2026–2027 Güz"], size=16, color=WHITE)
    s.notes_slide.notes_text_frame.text = ("Merhaba, ben " + NAME + ". Projem GitHub issue raporlarını hata, özellik ve "
                                           "soru olarak otomatik sınıflandırmak üzerine.")

    s = slide("Sorun: etiketlenmemiş issue kuyruğu",
              "Hata, özellik ve soru aynı kuyrukta birikiyor. Yeni bir depoda etiketli veri yok. Sorum: başka projelerden "
              "öğrenen bir model yeni projede ne kadar iyi?")
    card(s, 0.6, 1.8, 3.7, 3.1, "%33,8", "Hata olarak açılan raporlardan aslında hata olmayanlar (Herzig vd., 2013)", AMBER)
    text(s, 4.9, 1.9, 7.8, 4.5, [
        "Hata bildirimi, özellik isteği ve soru aynı kuyrukta birikir",
        "NLBSE’24 yarışması her proje için ayrı model eğitir",
        "Gerçek kullanımda etiketli verisi olmayan yeni depolar vardır",
        "Soru: projeler arası aktarımda hangi model ayakta kalır?"], size=22, gap=22)

    s = slide("Araştırma soruları ve hipotezler", "Üç soru ve üç hipotez, ana deneylerden önce öneri belgesinde sabitlendi.")
    table(s, 0.6, 1.6, 12.1, [
        ["", "Hipotez"],
        ["H1", "Proje içinde dönüştürücüler TF-IDF ve fastText’i geçer"],
        ["H2", "LOPO’da her öğrenen model geriler; dönüştürücülerde kayıp daha küçüktür"],
        ["H3", "Gövde metni F1’i artırır; veri azaldıkça dönüştürücü üstünlüğü büyür"]], [1.2, 10.9], size=20)

    s = slide("Veri: 3.000 issue, 5 proje, dengeli",
              f"Proje ve sınıf başına 100 eğitim, 100 test. Projelerin sözlükleri az örtüşüyor. Test kümesinde "
              f"{EDA['exact_overlap_train_test']} issue eğitimde birebir var; bunlar için duyarlılık analizi yaptım.")
    picture(s, "fig1_veri", 0.6, 1.5, 12.1, 4.2)
    text(s, 0.6, 6.1, 12.1, 0.8, ["bitcoin · react · vscode · opencv · tensorflow — resmî bölme: 1.500 eğitim / 1.500 test"],
         size=16, color=MUTED)

    s = slide("Yöntem: 6 model, 3 protokol",
              "Kural tabanlı baseline, iki TF-IDF modeli, fastText, SetFit ve RoBERTa. Üç protokol aynı test "
              "issue’larını kullandığı için karşılaştırmalar eşleştirilmiş.")
    table(s, 0.6, 1.6, 6.3, [["Model", "Tohum"]] + [[NAMES[m], str(seeds(m))] for m in MODELS], [4.8, 1.5], size=16)
    picture(s, "fig2_protokoller", 7.3, 1.6, 5.4, 2.8)
    text(s, 7.3, 4.6, 5.4, 2.3, ["Metrik: projeler arası ortalama makro-F1",
                                 "%95 bootstrap güven aralığı, Holm düzeltmesi",
                                 "McNemar, Friedman, Cohen d, Cliff δ"], size=16, color=MUTED)

    s = slide("Proje içinde fark küçük: TF-IDF yarışıyor",
              "Proje içi protokolde basit TF-IDF modelleri dönüştürücülerle yarışıyor. "
              f"H1 {h1_word()}.")
    picture(s, "fig3_ana_sonuclar", 0.6, 1.4, 7.6, 5.6)
    table(s, 8.5, 1.8, 4.3, [["Model", "İçi", "LOPO"]] + [[NAMES[m], M(m), M(m, "lopo")] for m in MODELS],
          [2.3, 1.0, 1.0], size=14)
    text(s, 8.5, 5.4, 4.3, 1.2, [f"H1 {h1_word()}"], size=20, color=AMBER)

    s = slide(f"Yeni projede en iyi model {NAMES[tb]}: %{M(tb, 'lopo')}",
              f"Projeyi dışarıda bırakınca klasik modeller {num(min(cl_drop))} ile {num(max(cl_drop))} puan kaybediyor. "
              f"Dönüştürücüler daha dayanıklı. H2 {h2_word()}.")
    picture(s, "fig4_projeler", 0.6, 1.4, 12.1, 3.9)
    cards = [(pct(drops[cb]["diff"]), f"{NAMES[cb]} kaybı (puan)", AMBER)] + [
        (pct(drops[t]["diff"]), f"{NAMES[t]} kaybı (puan)", TEAL) for t in TRANS]
    for i, (big, label, col) in enumerate(cards):
        card(s, 0.6 + 4.1 * i, 5.3, 3.8, 1.75, big, label, col)

    s = slide("Gövde metni önemli, yalnız başlık yetmiyor",
              f"Başlık+gövde, yalnız başlığa göre belirgin biçimde iyi. Girdi kısmı {h3_input_word()}; eğitim miktarı "
              f"kısmı {h3_size_word()}; dikkat: bu sonuç sabit eğitim ayarındaki tek RoBERTa koşusuna dayanıyor.")
    picture(s, "fig5_ablasyon", 0.6, 1.5, 12.1, 4.4)
    text(s, 0.6, 6.15, 12.1, 0.8, [f"H3 girdi: {h3_input_word()} (klasik modeller) · H3 veri miktarı: {h3_size_word()}"],
         size=18, color=AMBER)

    s = slide("Hatalar en çok “soru” sınıfında",
              f"Tüm modellerin birlikte yanlış yaptığı {S['errors']['all_models_wrong']} issue var; en kalabalık grup soru. "
              "Etiket gürültüsünü elle denetlemedim.")
    picture(s, "fig6_karisiklik", 0.6, 1.6, 12.1, 4.3)
    text(s, 0.6, 6.15, 12.1, 0.8, [f"Tüm modellerin yanıldığı: {S['errors']['all_models_wrong']} issue "
                                   f"({S['errors']['by_class']['question']} soru, {S['errors']['by_class']['bug']} hata, "
                                   f"{S['errors']['by_class']['feature']} özellik)"], size=18, color=MUTED)

    s = slide("Maliyet: klasik modeller çok daha ucuz",
              "Eğitim süresi log ölçekte. Proje içinde TF-IDF hem ucuz hem rekabetçi.")
    picture(s, "fig7_maliyet", 0.6, 1.5, 7.6, 5.4)
    c = S["cost"]
    table(s, 8.5, 2.0, 4.3, [["Model", "Eğitim (sn)"]] + [[NAMES[m], num(c[m]["within"]["train_s"], 1)] for m in LEARNED],
          [2.6, 1.7], size=15)

    s = slide("Sınırlılıklar",
              "Süre kısıtı nedeniyle dönüştürücülerde daha az tohum ve ablasyon koşabildim; bunu açıkça belirtiyorum.")
    text(s, 0.6, 1.6, 12.1, 5.2, [
        "Süre kısıtı: " + ", ".join(f"{NAMES[t]} {seeds(t)} tohum" for t in TRANS) + "; bazı ablasyonlar koşulmadı",
        "Dönüştürücülerde hiperparametre araması yok; klasik modeller çapraz doğrulamayla ayarlandı",
        "Yalnızca 5 popüler proje, İngilizce, dengeli sınıflar",
        "Etiketler bakımcılardan geliyor, gürültülü olabilir",
        "Beş projeyle Friedman / Wilcoxon testlerinin gücü düşük"], size=22, gap=24)

    s = slide("Sonuç",
              "Etiketli veriniz varsa TF-IDF ile başlayın; yeni bir depoda önceden eğitilmiş model kullanın. "
              "Dinlediğiniz için teşekkürler.")
    card(s, 0.6, 1.8, 3.8, 2.9, f"%{M(cb)}", f"Proje içi: {NAMES[cb]}", TEAL)
    card(s, 4.75, 1.8, 3.8, 2.9, f"%{M(cb, 'lopo')}", f"Aynı model yeni projede (LOPO)", AMBER)
    card(s, 8.9, 1.8, 3.8, 2.9, f"%{M(tb, 'lopo')}", f"{NAMES[tb]} yeni projede (LOPO)", TEAL)
    text(s, 0.6, 5.2, 12.1, 1.6, ["Araçlar yalnız proje içi değil, projeyi dışarıda bırakarak da değerlendirilmeli.",
                                  "Teşekkürler — Sorular?"], size=22)

    out = ROOT / f"Sunum_NLBSE24_{NO}.pptx"
    prs.save(out)
    print("written", out, len(prs.slides), "slides")
    return out


if __name__ == "__main__":
    build()
