"""Result-dependent facts shared by the paper, interim report, slides and project guide.

Everything is read from results/summary.json, so no number is typed by hand and verbal claims
("significant", "supported") follow the statistics.
"""
import json

from lib import ROOT, num, pct, pval

S = json.loads((ROOT / "results" / "summary.json").read_text())
EDA = json.loads((ROOT / "results" / "eda_summary.json").read_text())
ENV = json.loads((ROOT / "results" / "environment.json").read_text())

NAMES = {"rule": "Kural tabanlı", "lr": "TF-IDF + LR", "svm": "TF-IDF + SVM", "fasttext": "fastText",
         "setfit": "SetFit", "roberta": "RoBERTa"}
ORDER = ["rule", "lr", "svm", "fasttext", "setfit", "roberta"]
MODELS = [m for m in ORDER if f"{m}|within" in S["main"]]
LEARNED = [m for m in MODELS if m != "rule"]
CLASSICAL = [m for m in LEARNED if m in ("lr", "svm", "fasttext")]
TRANS = [m for m in LEARNED if m in ("setfit", "roberta")]
PROTO = {"within": "proje içi", "pooled": "birleşik", "lopo": "LOPO"}
REPOS = list(S["main"]["lr|within"]["per_repo"])
SHORT = {r: r.split("/")[1] for r in REPOS}


def M(model, proto="within"):
    """Mean cross-project macro-F1 in percent, formatted."""
    return pct(S["main"][f"{model}|{proto}"]["mean"])


def val(model, proto="within"):
    return 100 * S["main"][f"{model}|{proto}"]["mean"]


def seeds(model, proto="within"):
    return S["main"][f"{model}|{proto}"]["n_seeds"]


def pair(a, b, proto):
    """Statistics of a − b."""
    k = f"{a}|{b}|{proto}"
    if k in S["pairs"]:
        return S["pairs"][k]
    d = dict(S["pairs"][f"{b}|{a}|{proto}"])
    d.update(diff=-d["diff"], ci=[-d["ci"][1], -d["ci"][0]], cohen_d=-d["cohen_d"], cliffs_delta=-d["cliffs_delta"])
    return d


def ci_txt(ci):
    return f"[{pct(ci[0])}; {pct(ci[1])}]"


def p_txt(p, name="p"):
    return f"{name} &lt; 0,001" if p < 0.001 else f"{name} = {num(p, 3)}"


def diff_txt(a, b, proto):
    d = pair(a, b, proto)
    return f"{pct(d['diff'], 1, True)} puan, %95 GA {ci_txt(d['ci'])}, {p_txt(d['p_holm'], 'p<sub>Holm</sub>')}"


def better(a, b, proto):
    d = pair(a, b, proto)
    return d["diff"] > 0 and d["p_holm"] < 0.05


def worse(a, b, proto):
    d = pair(a, b, proto)
    return d["diff"] < 0 and d["p_holm"] < 0.05


def best(group, proto="within"):
    return max(group, key=lambda m: val(m, proto))


def verdict_h1():
    """Per transformer: number of classical baselines it beats significantly within project."""
    wins = {t: [c for c in CLASSICAL if better(t, c, "within")] for t in TRANS}
    if all(len(w) == len(CLASSICAL) for w in wins.values()):
        return "desteklenmiştir", wins
    if not any(wins.values()):
        return "desteklenmemiştir", wins
    return "kısmen desteklenmiştir", wins


def verdict_h2():
    """(a) every learned model drops significantly; (b) the drop is smaller for transformers than TF-IDF."""
    a = all(d["diff"] > 0 and d["p_holm"] < 0.05 for m, d in S["drops"].items())
    did = S["drop_difference"]
    b = {t: all(did[f"{t}|{c}"]["diff"] < 0 and did[f"{t}|{c}"]["ci"][1] < 0 for c in ("lr", "svm")) for t in TRANS}
    return a, b


def h3_size():
    return S["h3"]["advantage"]


def verdict_h3_input():
    res = {}
    for m in CLASSICAL:
        t, b = S["h3"]["input"][f"{m}|both-title"], S["h3"]["input"][f"{m}|both-body"]
        res[m] = dict(title=t, body=b)
    return res


def h1_word():
    return verdict_h1()[0]


def h2_word():
    a, b = verdict_h2()
    if a and all(b.values()):
        return "desteklenmiştir"
    return "kısmen desteklenmiştir" if a or any(b.values()) else "desteklenmemiştir"


def h3_input_word():
    v = verdict_h3_input()
    ok = [d["title"]["diff"] > 0 and d["title"]["ci"][0] > 0 for d in v.values()]
    return "desteklenmiştir" if all(ok) else "kısmen desteklenmiştir"


def h3_size_word():
    size = h3_size()
    if not size:
        return "sınanamamıştır"
    ok = [e["change_25_vs_100"]["diff"] > 0 and e["change_25_vs_100"]["ci"][0] > 0 for e in size.values()]
    return "desteklenmiştir" if all(ok) else ("kısmen desteklenmiştir" if any(ok) else "desteklenmemiştir")
