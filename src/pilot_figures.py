"""Figure 1 of the proposal: (a) body length, (b) cross-project vocabulary overlap, (c) pilot results.

Also writes results/pilot_stats.json (paired bootstrap of within - LOPO differences).
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import f1_score

from data import LABELS, REPOS, ROOT, SEED, load_split

warnings.filterwarnings("ignore")
for f in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"):
    font_manager.fontManager.addfont(f"/System/Library/Fonts/Supplemental/{f}")
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e7eb", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "axes.edgecolor": "#475569", "xtick.color": "#334155", "ytick.color": "#334155"})
TEAL, AMBER, SLATE = "#0f766e", "#d97706", "#64748b"
SHORT = {"bitcoin/bitcoin": "bitcoin", "facebook/react": "react", "microsoft/vscode": "vscode",
         "opencv/opencv": "opencv", "tensorflow/tensorflow": "tensorflow"}

tr, te = load_split("train"), load_split("test")
al = pd.concat([tr, te])
al["body_words"] = al.body.str.split().str.len()
eda = json.loads((ROOT / "results" / "eda_summary.json").read_text())
preds = pd.read_csv(ROOT / "results" / "baseline_predictions.csv", keep_default_na=False)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1.0, 0.95, 1.3]})

# (a) body length per project: violins with median marker
a = ax[0]
data = [np.log10(al[al.repo == r].body_words.clip(lower=1)) for r in REPOS]
vp = a.violinplot(data, showextrema=False, widths=0.8)
for body in vp["bodies"]:
    body.set_facecolor(TEAL); body.set_edgecolor("none"); body.set_alpha(0.55)
a.scatter(range(1, 6), [np.median(d) for d in data], s=14, color="white", edgecolor=TEAL, zorder=3, lw=1)
a.set_xticks(range(1, 6)); a.set_xticklabels([SHORT[r] for r in REPOS], rotation=35, ha="right")
a.set_yticks([0, 1, 2, 3]); a.set_yticklabels(["1", "10", "100", "1000"])
a.set_ylabel("Gövde uzunluğu (kelime)"); a.set_title("(a) Issue gövde uzunluğu", fontsize=8, loc="left", fontweight="bold")
a.grid(axis="x", visible=False)

# (b) vocabulary overlap
b = ax[1]
J = pd.DataFrame(eda["vocab_jaccard_top1000"]).loc[REPOS, REPOS].to_numpy()
off = np.where(np.eye(5, dtype=bool), np.nan, J)
im = b.imshow(off, cmap="YlOrBr", vmin=0.15, vmax=0.35)
for i in range(5):
    for j in range(5):
        if i != j:
            b.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", fontsize=6.8, color="white" if J[i, j] > 0.29 else "#1f2937")
        else:
            b.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f1f5f9"))
b.set_xticks(range(5)); b.set_yticks(range(5))
b.set_xticklabels([SHORT[r] for r in REPOS], rotation=35, ha="right")
b.set_yticklabels([SHORT[r] for r in REPOS])
b.set_title("(b) Kelime dağarcığı örtüşmesi", fontsize=8, loc="left", fontweight="bold")
for sp in b.spines.values():
    sp.set_visible(False)
b.tick_params(length=0); b.grid(False)

# (c) pilot results: dot-and-whisker with proper cross-repo bootstrap CIs
rng = np.random.default_rng(SEED)
NB = 1000
STATE = rng.integers(0, 2**31 - 1, NB)  # shared resampling seeds -> paired bootstrap across models/protocols


def cross_repo_boot(model, protocol):
    d = preds[(preds.model == model) & (preds.protocol == protocol)]
    parts = [(g.y.to_numpy(), g.pred.to_numpy()) for _, g in d.groupby("repo")]
    mean = np.mean([f1_score(y, p, average="macro", labels=LABELS) for y, p in parts])
    return mean, STATE, parts


def draws_for(parts, state):
    out = np.zeros(NB)
    for k in range(NB):
        r = np.random.default_rng(state[k])
        out[k] = np.mean([f1_score(y[i], p[i], average="macro", labels=LABELS)
                          for y, p in parts for i in [r.integers(0, len(y), len(y))]])
    return out


c = ax[2]
models = ["Rule (keywords)", "TF-IDF + LR", "TF-IDF + SVM"]
labels_tr = ["Kural tabanlı", "TF-IDF + LR", "TF-IDF + SVM"]
protos = [("within", TEAL, "o", "Proje içi"), ("pooled", AMBER, "s", "Birleşik (5 proje)"),
          ("lopo", SLATE, "D", "Projeyi dışarıda bırak")]
summary, store = {}, {}
for mi_, m in enumerate(models):
    for pi, (p, col, mk, lab) in enumerate(protos):
        if m == "Rule (keywords)" and p != "within":
            continue
        mean, state, parts = cross_repo_boot(m, p)
        dr = draws_for(parts, state)
        store[(m, p)] = dr
        lo, hi = np.percentile(dr, [2.5, 97.5])
        summary[f"{m}|{p}"] = dict(mean=mean, lo=lo, hi=hi)
        y = (2 - mi_) + ((1 - pi) * 0.22 if m != "Rule (keywords)" else 0)
        c.errorbar(mean * 100, y, xerr=[[(mean - lo) * 100], [(hi - mean) * 100]], fmt=mk, color=col, ms=4.2,
                   elinewidth=1.1, capsize=1.8, label=lab if mi_ == 1 else None)
c.axvline(100 / 3, color="#334155", lw=0.6, ls="--")
c.text(100 / 3 + 0.8, 2.55, "şans", fontsize=6.3, color="#334155")
c.set_yticks([2, 1, 0]); c.set_yticklabels(labels_tr); c.set_ylim(-0.5, 2.7); c.set_xlim(30, 85)
c.set_xlabel("Projeler arası ortalama makro-F1 (%)")
c.set_title("(c) Pilot sonuçlar (%95 bootstrap GA)", fontsize=8, loc="left", fontweight="bold")
c.grid(axis="y", visible=False)
c.legend(fontsize=6, frameon=False, loc="upper right", handletextpad=0.2, borderpad=0.1, labelspacing=0.3)
plt.tight_layout(w_pad=1.0)
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "fig1_eda_pilot.png", dpi=300)
fig.savefig(ROOT / "figures" / "fig1_eda_pilot.pdf")

# paired bootstrap differences (same resampling seeds -> paired)
stats = {"summary": summary}
for m in ("TF-IDF + LR", "TF-IDF + SVM"):
    d = store[(m, "within")] - store[(m, "lopo")]
    stats[f"{m}: within - lopo"] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)),
                                        hi=float(np.percentile(d, 97.5)))
d = store[("TF-IDF + LR", "pooled")] - store[("TF-IDF + LR", "within")]
stats["TF-IDF + LR: pooled - within"] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)),
                                            hi=float(np.percentile(d, 97.5)))
(ROOT / "results" / "pilot_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
