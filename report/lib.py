"""Shared helpers of the report builders: references (IEEE order of first citation), Turkish typography,
cover page and PDF writing."""
import os
from pathlib import Path

os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")
from weasyprint import HTML  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = str(ROOT / "report") + "/"
NAME = "MHD ANAS DAAS"
_no = ROOT / "student_no.txt"          # local file, not committed
NO = _no.read_text().strip() if _no.exists() else "XXXXXXXXXX"
REPO_URL = "https://github.com/Anashoms/nlbse24-issue-classification"
TITLE = "GitHub Issue Raporlarının Sınıflandırılması: Projeler Arası Değerlendirmede Dönüştürücü ve Klasik Metin Modelleri"
COURSE = "VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği"

REFS = {
    "nlbse": "R. Kallis, G. Colavito, A. Al-Kaswan, L. Pascarella, O. Chaparro, and P. Rani, “The NLBSE’24 tool competition,” <i>Proc. 3rd Int. Workshop on Natural Language-based Software Engineering (NLBSE’24)</i>, 2024.",
    "herzig": "K. Herzig, S. Just, and A. Zeller, “It’s not a bug, it’s a feature: How misclassification impacts bug prediction,” <i>Proc. ICSE</i>, 2013, pp. 392–401.",
    "kochhar": "P. S. Kochhar, T.-D. B. Le, and D. Lo, “It’s not a bug, it’s a feature: Does misclassification affect bug localization?” <i>Proc. MSR</i>, 2014, pp. 296–299.",
    "fan": "Y. Fan, X. Xia, D. Lo, and A. E. Hassan, “Chaff from the wheat: Characterizing and determining valid bug reports,” <i>IEEE Trans. Softw. Eng.</i>, vol. 46, no. 5, pp. 495–525, 2020.",
    "antoniol": "G. Antoniol, K. Ayari, M. Di Penta, F. Khomh, and Y.-G. Guéhéneuc, “Is it a bug or an enhancement? A text-based approach to classify change requests,” <i>Proc. CASCON</i>, 2008, doi: 10.1145/1463788.1463819.",
    "tt19": "R. Kallis, A. Di Sorbo, G. Canfora, and S. Panichella, “Ticket Tagger: Machine learning driven issue classification,” <i>Proc. IEEE ICSME</i>, 2019, pp. 406–409.",
    "tt21": "R. Kallis, A. Di Sorbo, G. Canfora, and S. Panichella, “Predicting issue types on GitHub,” <i>Sci. Comput. Program.</i>, vol. 205, art. 102598, 2021.",
    "izadi": "M. Izadi, K. Akbari, and A. Heydarnoori, “Predicting the objective and priority of issue reports in software repositories,” <i>Empir. Softw. Eng.</i>, vol. 27, no. 2, 2022.",
    "catiss": "M. Izadi, “CatIss: An intelligent tool for categorizing issues reports using transformers,” <i>Proc. IEEE/ACM 1st Int. Workshop on NLBSE</i>, 2022, pp. 44–47.",
    "siddiq": "M. L. Siddiq and J. C. S. Santos, “BERT-based GitHub issue report classification,” <i>Proc. IEEE/ACM 1st Int. Workshop on NLBSE</i>, 2022, pp. 33–36.",
    "colavito22": "G. Colavito, F. Lanubile, and N. Novielli, “Issue report classification using pre-trained language models,” <i>Proc. IEEE/ACM 1st Int. Workshop on NLBSE</i>, 2022, pp. 29–32.",
    "colavito": "G. Colavito, F. Lanubile, and N. Novielli, “Few-shot learning for issue report classification,” <i>Proc. IEEE/ACM 2nd Int. Workshop on NLBSE</i>, 2023, pp. 16–19.",
    "aracena": "G. Aracena, K. Luster, F. Santos, I. Steinmacher, and M. A. Gerosa, “Applying large language models API to issue classification problem,” <i>Proc. NLBSE’24</i>, 2024, arXiv:2401.04637.",
    "vdmosel": "J. von der Mosel, A. Trautsch, and S. Herbold, “On the validity of pre-trained transformers for natural language processing in the software engineering domain,” <i>IEEE Trans. Softw. Eng.</i>, 2022, doi: 10.1109/TSE.2022.3178469.",
    "zimmermann": "T. Zimmermann, N. Nagappan, H. Gall, E. Giger, and B. Murphy, “Cross-project defect prediction: A large scale experiment on data vs. domain vs. process,” <i>Proc. ESEC/FSE</i>, 2009, pp. 91–100.",
    "bert": "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” <i>Proc. NAACL-HLT</i>, 2019, pp. 4171–4186.",
    "roberta": "Y. Liu <i>et al.</i>, “RoBERTa: A robustly optimized BERT pretraining approach,” arXiv:1907.11692, 2019.",
    "mpnet": "K. Song, X. Tan, T. Qin, J. Lu, and T.-Y. Liu, “MPNet: Masked and permuted pre-training for language understanding,” <i>Adv. Neural Inf. Process. Syst.</i>, vol. 33, 2020.",
    "sbert": "N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese BERT-networks,” <i>Proc. EMNLP-IJCNLP</i>, 2019, pp. 3982–3992.",
    "setfit": "L. Tunstall <i>et al.</i>, “Efficient few-shot learning without prompts,” arXiv:2209.11055, 2022.",
    "fasttext": "A. Joulin, E. Grave, P. Bojanowski, and T. Mikolov, “Bag of tricks for efficient text classification,” <i>Proc. EACL</i>, vol. 2, 2017, pp. 427–431.",
    "adamw": "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” <i>Proc. ICLR</i>, 2019.",
    "demsar": "J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” <i>J. Mach. Learn. Res.</i>, vol. 7, pp. 1–30, 2006.",
    "dietterich": "T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” <i>Neural Comput.</i>, vol. 10, no. 7, pp. 1895–1923, 1998.",
    "mcnemar": "Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153–157, 1947.",
    "holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” <i>Scand. J. Statist.</i>, vol. 6, no. 2, pp. 65–70, 1979.",
    "cliff": "N. Cliff, “Dominance statistics: Ordinal analyses to answer ordinal questions,” <i>Psychol. Bull.</i>, vol. 114, no. 3, pp. 494–509, 1993.",
    "sklearn": "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825–2830, 2011.",
    "hf": "T. Wolf <i>et al.</i>, “Transformers: State-of-the-art natural language processing,” <i>Proc. EMNLP: System Demonstrations</i>, 2020, pp. 38–45.",
}


class Cites:
    def __init__(self):
        self.order = []

    def __call__(self, *keys):
        nums = []
        for k in keys:
            if k not in REFS:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return ", ".join(f"[{n}]" for n in sorted(nums))

    def html(self):
        return "".join(f"<p>{i + 1}. {REFS[k]}</p>" for i, k in enumerate(self.order))


def tr_upper(t):
    return t.replace("i", "İ").replace("ı", "I").upper()


def sc(text):
    """Small-caps heading (first letter large, rest smaller capitals)."""
    out = []
    for w in text.split(" "):
        if w and w[0].isalpha():
            out.append(f"{tr_upper(w[0])}<span style='font-size:8pt'>{tr_upper(w[1:])}</span>")
        else:
            out.append(w)
    return " ".join(out)


def dc(s):
    return str(s).replace(".", ",")


def num(x, d=1, sign=False):
    """Turkish decimal comma and typographic minus."""
    return f"{x:{'+' if sign else ''}.{d}f}".replace(".", ",").replace("-", "−")


def pct(x, d=1, sign=False):
    """A proportion as a percentage number (no % sign)."""
    return num(100 * x, d, sign)


def pval(p):
    return "&lt;0,001" if p < 0.001 else num(p, 3)


def thou(n):
    return f"{int(n):,}".replace(",", ".")


def table(number, caption, head, rows, cls="", align=None, sep=()):
    """Booktabs-style table. align: string of 'l'/'c' per column."""
    n = len(head)
    align = align or "l" + "c" * (n - 1)
    c = lambda i: " class='c'" if align[i] == "c" else ""
    body = "".join("<tr%s>" % (" class='sep'" if r in sep else "") + "".join(f"<td{c(i)}>{v}</td>" for i, v in enumerate(row)) + "</tr>"
                   for r, row in enumerate(rows))
    return (f"<div class='tw {cls}'><div class='tcap'><span class='tn'>{sc('Tablo ' + number)}</span>{caption}</div><table><tr>"
            + "".join(f"<th{c(i)}>{h}</th>" for i, h in enumerate(head)) + f"</tr>{body}</table></div>")


def figure(src, number, caption, wide=False):
    return (f"<figure{' class=\"wide\"' if wide else ''}><img src='../figures/{src}.png'>"
            f"<figcaption><b>Şek. {number}.</b> {caption}</figcaption></figure>")


def head(doc_title, css="proposal.css"):
    return (f"<!doctype html><html lang='tr'><head><meta charset='utf-8'><title>{doc_title} — {NAME}</title>"
            f"<link rel='stylesheet' href='{css}'></head><body>")


def cover(doc_title, subtitle_line):
    return head(doc_title) + f"""<section class="cover"><img src="assets/fsmvu_logo.png"><div class="block">
<p>T.C.</p><p>FATİH SULTAN MEHMET VAKIF ÜNİVERSİTESİ</p><p>Lisansüstü Eğitim Enstitüsü</p><p>Yapay Zekâ ve Veri Mühendisliği Bölümü</p>
<p class="gap">{COURSE}</p>
<p>Dönem Projesi – {subtitle_line}</p>
<p class="gap">{NAME} – {NO}</p>
<p class="gap">Ders Sorumlusu: Dr. Öğr. Üyesi Samet Kaya</p><p>2026–2027 Güz Dönemi</p></div></section></body></html>"""


def write_pdf(out, cover_html, body_html):
    """Cover and body are rendered separately so that page numbers start at 1 after the cover."""
    a = HTML(string=cover_html, base_url=BASE).render()
    b = HTML(string=body_html, base_url=BASE).render()
    a.copy(a.pages + b.pages).write_pdf(out)
    print("written", out, f"({len(a.pages)} cover + {len(b.pages)} pages)")
    return len(b.pages)
