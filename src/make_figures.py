"""All figures of the final report, built from results/eda_summary.json and results/summary.json.

    python make_figures.py        -> figures/*.png and *.pdf (Turkish labels)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

from data import LABELS, REPOS, ROOT, load_split

for f in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"):
    p = f"/System/Library/Fonts/Supplemental/{f}"
    if (ROOT / p).exists() or __import__("os").path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e7eb", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "axes.edgecolor": "#475569", "xtick.color": "#334155", "ytick.color": "#334155",
                     "legend.frameon": False})

# colour follows the model in every figure (validated categorical palette; the baseline is neutral grey)
MODELS = ["rule", "lr", "svm", "fasttext", "setfit", "roberta"]
NAMES = {"rule": "Kural tabanlı", "lr": "TF-IDF + LR", "svm": "TF-IDF + SVM", "fasttext": "fastText",
         "setfit": "SetFit", "roberta": "RoBERTa"}
COLOR = {"rule": "#9ca3af", "lr": "#0d9488", "svm": "#d97706", "fasttext": "#2a78d6", "setfit": "#be123c", "roberta": "#7c3aed"}
MARK = {"rule": "X", "lr": "o", "svm": "s", "fasttext": "^", "setfit": "D", "roberta": "P"}
SHORT = {r: r.split("/")[1] for r in REPOS}
CLASS_TR = {"bug": "hata", "feature": "özellik", "question": "soru"}
PROTO_TR = {"within": "Proje içi", "pooled": "Birleşik", "lopo": "LOPO"}
FIG = ROOT / "figures"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


def title(ax, text):
    ax.set_title(text, fontsize=8, loc="left", fontweight="bold")


def heat(ax, values, rows, cols, vmin, vmax, fmt, cmap="YlOrBr", dark=0.62):
    ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f1f5f9"))
                continue
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=6.8,
                    color="white" if (v - vmin) / (vmax - vmin) > dark else "#1f2937")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_data():
    eda = json.loads((ROOT / "results" / "eda_summary.json").read_text())
    al = pd.concat([load_split("train"), load_split("test")])
    al["words"] = al.body.str.split().str.len()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1.15, 0.8, 1.05]})
    a = ax[0]
    data = [np.log10(al[al.repo == r].words.clip(lower=1)) for r in REPOS]
    for body in a.violinplot(data, showextrema=False, widths=0.8)["bodies"]:
        body.set_facecolor("#0d9488"); body.set_edgecolor("none"); body.set_alpha(0.55)
    a.scatter(range(1, 6), [np.median(d) for d in data], s=14, color="white", edgecolor="#0d9488", zorder=3, lw=1)
    a.set_xticks(range(1, 6)); a.set_xticklabels([SHORT[r] for r in REPOS], rotation=35, ha="right")
    a.set_yticks([0, 1, 2, 3]); a.set_yticklabels(["1", "10", "100", "1000"]); a.grid(axis="x", visible=False)
    a.set_ylabel("Gövde uzunluğu (kelime)"); title(a, "(a) Gövde uzunluğu")
    b = ax[1]
    v = [100 * eda["code_block_rate_by_label"][l] for l in LABELS]
    b.bar([CLASS_TR[l] for l in LABELS], v, color="#64748b", width=0.6)
    for i, x in enumerate(v):
        b.text(i, x + 1.2, f"%{x:.0f}", ha="center", fontsize=7)
    b.set_ylim(0, 70); b.set_ylabel("Kod bloğu içeren issue (%)"); b.grid(axis="x", visible=False)
    title(b, "(b) Sınıfa göre kod bloğu")
    J = pd.DataFrame(eda["vocab_jaccard_top1000"]).loc[REPOS, REPOS].to_numpy()
    J = np.where(np.eye(5, dtype=bool), np.nan, J)
    names = [SHORT[r] for r in REPOS]
    heat(ax[2], J, names, names, 0.15, 0.35, lambda x: f"{x:.2f}".replace(".", ","))
    title(ax[2], "(c) Sözlük örtüşmesi (Jaccard)")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig1_veri")


def fig_protocols():
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.45))
    for a, (name, train_cols) in zip(ax, [("Proje içi", [2]), ("Birleşik", [0, 1, 2, 3, 4]), ("LOPO", [0, 1, 3, 4])]):
        for i in range(5):
            a.add_patch(plt.Rectangle((i, 1), 0.9, 0.9, color="#0d9488" if i in train_cols else "#e5e7eb"))
            a.add_patch(plt.Rectangle((i, 0), 0.9, 0.9, color="#d97706" if i == 2 else "#e5e7eb"))
        a.set_xlim(-0.1, 5); a.set_ylim(-0.1, 2); a.set_aspect("equal"); a.axis("off")
        a.set_title(name, fontsize=7.5, fontweight="bold", pad=2)
    ax[0].text(-0.35, 1.45, "eğitim", ha="right", va="center", fontsize=6.5)
    ax[0].text(-0.35, 0.45, "test", ha="right", va="center", fontsize=6.5)
    fig.text(0.5, 0.2, "Her kare bir proje; test edilen proje ortadaki karedir.", ha="center", fontsize=6.5, color="#475569")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig2_protokoller")


def fig_main(S):
    models = [m for m in MODELS if f"{m}|within" in S["main"]]
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    style = {"within": dict(marker="o", mfc="#0f172a"), "pooled": dict(marker="s", mfc="#ffffff"),
             "lopo": dict(marker="D", mfc="#d97706")}
    for i, m in enumerate(models):
        for off, proto in zip((-0.22, 0, 0.22), ("within", "pooled", "lopo")):
            c = S["main"].get(f"{m}|{proto}")
            if not c:
                continue
            lo, hi = c["ci"]
            ax.plot([100 * lo, 100 * hi], [i + off, i + off], color=COLOR[m], lw=1.6, solid_capstyle="round")
            ax.plot(100 * c["mean"], i + off, ms=4.6, mec="#0f172a", mew=0.7, ls="", **style[proto])
    ax.set_yticks(range(len(models))); ax.set_yticklabels([NAMES[m] for m in models]); ax.invert_yaxis()
    ax.set_xlabel("Projeler arası ortalama makro-F1 (%)"); ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], ls="", ms=4.6, mec="#0f172a", mew=0.7, label=PROTO_TR[p], **style[p]) for p in style]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, 1.12), ncol=3, fontsize=7)
    save(fig, "fig3_ana_sonuclar")


def fig_projects(S):
    models = [m for m in MODELS if f"{m}|within" in S["main"] and f"{m}|lopo" in S["main"]]
    tabs = {p: 100 * np.array([[S["main"][f"{m}|{p}"]["per_repo"][r] for r in REPOS] for m in models]) for p in ("within", "lopo")}
    delta = tabs["within"] - tabs["lopo"]
    vmin, vmax = min(t.min() for t in tabs.values()), max(t.max() for t in tabs.values())
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.15))
    names = [SHORT[r] for r in REPOS]
    rows = [NAMES[m] for m in models]
    heat(ax[0], tabs["within"], rows, names, vmin, vmax, lambda x: f"{x:.0f}", cmap="BuGn")
    heat(ax[1], tabs["lopo"], [""] * len(rows), names, vmin, vmax, lambda x: f"{x:.0f}", cmap="BuGn")
    lim = max(abs(delta).max(), 1)
    heat(ax[2], delta, [""] * len(rows), names, -lim, lim, lambda x: f"{x:+.0f}".replace("-", "−"), cmap="RdBu_r", dark=0.82)
    title(ax[0], "(a) Proje içi makro-F1"); title(ax[1], "(b) LOPO makro-F1"); title(ax[2], "(c) Kayıp: (a) − (b)")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig4_projeler")


def fig_ablation(S):
    ab = S["ablations"]
    models = [m for m in MODELS[1:] if f"{m}|input|both" in ab]
    # the truncation-length panel is drawn only if more than one length was actually run
    lengths = sum(any(f"{m}|max_len|{l}" in ab for m in models) for l in ("128", "256", "512")) > 1
    fig, ax = plt.subplots(1, 2 + lengths, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.15, 1, 1][:2 + lengths]})

    def series(a, factor, levels, keys, offsets=True):
        for j, m in enumerate(models):
            xs, ys, es = [], [], []
            for i, level in enumerate(levels):
                e = ab.get(f"{m}|{factor}|{level}")
                if e:
                    xs.append(i + ((j - (len(models) - 1) / 2) * 0.09 if offsets else 0))
                    ys.append(100 * e["mean"]); es.append(100 * e["std"])
            if xs:
                a.errorbar(xs, ys, yerr=es, color=COLOR[m], marker=MARK[m], ms=4, lw=0 if offsets else 1.6,
                           elinewidth=1, capsize=0, label=NAMES[m])
        a.set_xticks(range(len(levels))); a.set_xticklabels(keys); a.grid(axis="x", visible=False)
        a.set_xlim(-0.45, len(levels) - 0.55)

    series(ax[0], "input", ["title", "body", "both"], ["başlık", "gövde", "başlık+gövde"])
    series(ax[1], "frac", ["0.25", "0.5", "1.0"], ["%25", "%50", "%100"], offsets=False)
    if lengths:
        series(ax[2], "max_len", ["128", "256", "512"], ["128", "256", "512"], offsets=False)
        title(ax[2], "(c) Kırpma (belirteç)")
    ax[0].set_ylabel("Proje içi makro-F1 (%)")
    title(ax[0], "(a) Girdi"); title(ax[1], "(b) Eğitim verisi oranı")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.06), fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_ablasyon")


def fig_confusion(S):
    main = S["main"]
    best = lambda group: max((m for m in group if f"{m}|within" in main), key=lambda m: main[f"{m}|within"]["mean"])
    picks = [(best(["lr", "svm", "fasttext"]), "within"), (best(["lr", "svm", "fasttext"]), "lopo")]
    if any(f"{m}|within" in main for m in ("setfit", "roberta")):
        t = best(["setfit", "roberta"])
        picks += [(t, "within"), (t, "lopo")]
    fig, ax = plt.subplots(1, len(picks), figsize=(1.8 * len(picks), 1.85))
    labels = [CLASS_TR[l] for l in LABELS]
    for k, (a, (m, p)) in enumerate(zip(ax, picks)):
        heat(a, 100 * np.array(S["confusion"][f"{m}|{p}"]), labels if k == 0 else [""] * 3, labels, 0, 100,
             lambda x: f"{x:.0f}", cmap="Blues", dark=0.55)
        a.set_aspect("equal")
        title(a, f"{NAMES[m]}, {PROTO_TR[p]}")
    ax[0].set_ylabel("Gerçek sınıf")
    fig.supxlabel("Tahmin edilen sınıf", fontsize=7.5, y=0.02)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig6_karisiklik")


def fig_cost(S):
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for m in MODELS[1:]:
        c, r = S["cost"].get(m, {}), S["main"].get(f"{m}|within")
        if r and "within" in c:
            x, y = max(c["within"]["train_s"], 1e-2), 100 * r["mean"]
            ax.scatter(x, y, s=34, color=COLOR[m], marker=MARK[m], zorder=3)
            ax.annotate(NAMES[m], (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7, color="#1f2937")
    ax.set_xscale("log")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi * 4)
    ax.set_xlabel("Proje başına eğitim süresi, medyan (sn, log ölçek)")
    ax.set_ylabel("Proje içi makro-F1 (%)")
    save(fig, "fig7_maliyet")


if __name__ == "__main__":
    S = json.loads((ROOT / "results" / "summary.json").read_text())
    fig_data(); fig_protocols(); fig_main(S); fig_projects(S); fig_ablation(S); fig_confusion(S); fig_cost(S)
