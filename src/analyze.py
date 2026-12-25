"""Turn the raw runs (results/runs/*.jsonl) into every table and statistical test of the study.

Outputs: results/summary.json (all numbers quoted in the reports) and results/tables/*.csv.
    python analyze.py            (add --allow-partial to analyse an unfinished experiment)
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from common import CODE, RUNS, SEEDS, TEST, TRAIN, plan, run_key
from data import LABELS, REPOS, ROOT

OUT = ROOT / "results" / "tables"
MODELS = ["rule", "lr", "svm", "fasttext", "setfit", "roberta"]
NAMES = {"rule": "Kural tabanlı", "lr": "TF-IDF + LR", "svm": "TF-IDF + SVM", "fasttext": "fastText",
         "setfit": "SetFit", "roberta": "RoBERTa"}
TRANSFORMERS, TFIDF = ["setfit", "roberta"], ["lr", "svm"]
B = 10_000
ALPHA = 0.05

y_all = np.array([LABELS.index(l) for l in TEST.label])
repo_idx = {r: np.where(TEST.repo.values == r)[0] for r in REPOS}

# the same bootstrap resamples (test issues, stratified by project) are used everywhere -> paired tests
rng = np.random.default_rng(42)
W = {r: rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=B).astype(np.float32) for r, i in repo_idx.items()}


# ------------------------------------------------------------------ loading
def load(allow_partial):
    runs, missing = {}, []
    for m in MODELS:
        path = RUNS / f"{m}.jsonl"
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
        for row in rows:
            pred = np.full(len(TEST), -1, dtype=np.int8)
            pred[row["test_idx"]] = [{"b": 0, "f": 1, "q": 2}[c] for c in row["pred"]]
            row["array"] = pred
            runs[run_key(row)] = row
        missing += [c for c in plan(m, m in TRANSFORMERS) if run_key(c) not in runs]
    if missing and not allow_partial:
        sys.exit(f"{len(missing)} runs are missing, e.g. {run_key(missing[0])}. Run run_experiments.sh first.")
    return runs, missing


def get(runs, model, protocol, seed, inp="both", frac=1.0, max_len=None):
    """Prediction vector over the whole test set for one (model, protocol, seed) configuration."""
    if max_len is None:
        max_len = 256 if model in TRANSFORMERS else 0
    repos = ["all"] if protocol == "pooled" else REPOS
    out = np.full(len(TEST), -1, dtype=np.int8)
    for r in repos:
        row = runs.get("|".join(map(str, (model, protocol, r, inp, max_len, frac, seed))))
        if row is None:
            return None
        out[row["test_idx"]] = row["array"][row["test_idx"]]
    return out


def seeds_of(runs, model, protocol, **kw):
    preds = [get(runs, model, protocol, s, **kw) for s in SEEDS]
    return [p for p in preds if p is not None]


# ------------------------------------------------------------------ metrics
def macro_f1_from_counts(c):
    """c: (..., 9) confusion counts indexed 3*true+pred -> macro-F1."""
    c = c.reshape(c.shape[:-1] + (3, 3))
    tp = np.einsum("...ii->...i", c)
    denom = c.sum(-1) + c.sum(-2)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0).mean(-1)


def onehot(pred, idx):
    o = np.zeros((len(idx), 9), dtype=np.float32)
    o[np.arange(len(idx)), 3 * y_all[idx] + pred[idx]] = 1
    return o


def per_repo_f1(pred, exclude=None):
    out = []
    for r in REPOS:
        idx = repo_idx[r]
        if exclude is not None:
            idx = idx[~np.isin(idx, exclude)]
        out.append(float(macro_f1_from_counts(onehot(pred, idx).sum(0))))
    return out


_cache = {}


def boot(preds, key):
    """Bootstrap distribution (B,) of the cross-project mean macro-F1, averaged over seeds."""
    if key not in _cache:
        total = np.zeros(B)
        for p in preds:
            for r in REPOS:
                total += macro_f1_from_counts(W[r] @ onehot(p, repo_idx[r]))
        _cache[key] = total / (len(preds) * len(REPOS))
    return _cache[key]


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def p_boot(diff):
    """Two-sided bootstrap p-value for H0: difference = 0."""
    return float(min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (len(diff) + 1), (np.sum(diff >= 0) + 1) / (len(diff) + 1))))


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((np.sum(a[:, None] > b[None, :]) - np.sum(a[:, None] < b[None, :])) / (len(a) * len(b)))


def cohen_d_paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan")


def majority(preds):
    """Most frequent label over seeds for every test issue (ties -> first seed)."""
    stack = np.stack(preds)
    votes = np.stack([(stack == k).sum(0) for k in range(3)])
    best = votes.argmax(0)
    first = stack[0]
    return np.where(votes[first, np.arange(len(first))] == votes.max(0), first, best)


# ------------------------------------------------------------------ analysis
def config_stats(runs, model, protocol, **kw):
    preds = seeds_of(runs, model, protocol, **kw)
    if not preds:
        return None
    mat = np.array([per_repo_f1(p) for p in preds])                  # seeds x repos
    dist = boot(preds, (model, protocol, tuple(sorted(kw.items()))))
    y_p = [(y_all, p) for p in preds]
    prf = {}
    for k, lab in enumerate(LABELS):
        vals = []
        for p in preds:
            row = []
            for r in REPOS:
                i = repo_idx[r]
                tp = np.sum((p[i] == k) & (y_all[i] == k))
                prec = tp / max(np.sum(p[i] == k), 1)
                rec = tp / max(np.sum(y_all[i] == k), 1)
                row.append((prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)))
            vals.append(np.mean(row, axis=0))
        prf[lab] = dict(zip(("precision", "recall", "f1"), map(float, np.mean(vals, axis=0))))
    return dict(mean=float(mat.mean()), std=float(mat.mean(1).std(ddof=1)) if len(preds) > 1 else 0.0,
                ci=ci(dist), n_seeds=len(preds), per_repo=dict(zip(REPOS, map(float, mat.mean(0)))),
                per_seed=list(map(float, mat.mean(1))), per_class=prf,
                accuracy=float(np.mean([np.mean(p[p >= 0] == y_all[p >= 0]) for p in preds])),
                matrix=mat.tolist())


def diff_stats(a, b, da, db):
    """a, b: config_stats; da, db: their bootstrap distributions."""
    diff = da - db
    pa, pb = np.array([a["per_repo"][r] for r in REPOS]), np.array([b["per_repo"][r] for r in REPOS])
    out = dict(diff=a["mean"] - b["mean"], ci=ci(diff), p=p_boot(diff), cohen_d=cohen_d_paired(pa, pb),
               cliffs_delta=cliffs_delta(np.ravel(a["matrix"]), np.ravel(b["matrix"])),
               wins=int(np.sum(pa > pb)))
    out["wilcoxon_p"] = float(stats.wilcoxon(pa, pb).pvalue) if np.any(pa != pb) else 1.0
    out["ttest_p"] = float(stats.ttest_rel(pa, pb).pvalue) if np.any(pa != pb) else 1.0
    return out


def main(allow_partial=False):
    OUT.mkdir(parents=True, exist_ok=True)
    runs, missing = load(allow_partial)
    S = {"n_runs": len(runs), "n_missing": len(missing), "bootstrap": B}
    models = [m for m in MODELS if seeds_of(runs, m, "within")]

    # ---- main results
    main_res, rows = {}, []
    for m in models:
        for proto in ("within", "pooled", "lopo"):
            c = config_stats(runs, m, proto)
            if c:
                main_res[f"{m}|{proto}"] = c
                rows.append(dict(model=NAMES[m], protocol=proto, macro_f1=c["mean"], std=c["std"], ci_low=c["ci"][0],
                                 ci_high=c["ci"][1], accuracy=c["accuracy"], n_seeds=c["n_seeds"],
                                 **{r.split("/")[1]: c["per_repo"][r] for r in REPOS},
                                 **{f"{l}_{k}": c["per_class"][l][k] for l in LABELS for k in ("precision", "recall", "f1")}))
    pd.DataFrame(rows).to_csv(OUT / "main_results.csv", index=False)
    S["main"] = main_res
    bd = lambda m, p: _cache[(m, p, ())]

    # ---- pairwise model comparisons (within and LOPO)
    pairs, rows = {}, []
    for proto in ("within", "lopo", "pooled"):
        have = [m for m in models if f"{m}|{proto}" in main_res]
        for a, b in combinations(have, 2):
            d = diff_stats(main_res[f"{a}|{proto}"], main_res[f"{b}|{proto}"], bd(a, proto), bd(b, proto))
            pairs[f"{a}|{b}|{proto}"] = d
        keys = [k for k in pairs if k.endswith("|" + proto)]
        for k, adj in zip(keys, holm(np.array([pairs[k]["p"] for k in keys]))):
            pairs[k]["p_holm"] = float(adj)
            a, b, _ = k.split("|")
            rows.append(dict(protocol=proto, model_a=NAMES[a], model_b=NAMES[b], **{x: pairs[k][x] for x in
                             ("diff", "p", "p_holm", "cohen_d", "cliffs_delta", "wins", "wilcoxon_p", "ttest_p")},
                             ci_low=pairs[k]["ci"][0], ci_high=pairs[k]["ci"][1]))
    pd.DataFrame(rows).to_csv(OUT / "pairwise_bootstrap.csv", index=False)
    S["pairs"] = pairs

    # ---- McNemar exact test per project (seed-majority prediction), Holm over all tests of a protocol
    rows = []
    for proto in ("within", "lopo"):
        have = [m for m in models if f"{m}|{proto}" in main_res and m != "rule"]
        maj = {m: majority(seeds_of(runs, m, proto)) for m in have}
        block = []
        for a, b in combinations(have, 2):
            for r in REPOS:
                i = repo_idx[r]
                ca, cb = maj[a][i] == y_all[i], maj[b][i] == y_all[i]
                n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
                p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
                block.append(dict(protocol=proto, model_a=NAMES[a], model_b=NAMES[b], repo=r,
                                  only_a_correct=n01, only_b_correct=n10, p=p))
        for row, adj in zip(block, holm(np.array([x["p"] for x in block]))):
            row["p_holm"] = float(adj)
        rows += block
    mc = pd.DataFrame(rows)
    mc.to_csv(OUT / "mcnemar.csv", index=False)
    S["mcnemar"] = {f"{p}|{a}|{b}": int((g.p_holm < ALPHA).sum())
                    for (p, a, b), g in mc.groupby(["protocol", "model_a", "model_b"])}

    # ---- Friedman + Nemenyi over the 5 projects (exploratory)
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}
    fried = {}
    for proto in ("within", "lopo"):
        have = [m for m in models if f"{m}|{proto}" in main_res]
        if len(have) < 3:
            continue
        tab = np.array([[main_res[f"{m}|{proto}"]["per_repo"][r] for m in have] for r in REPOS])
        res = stats.friedmanchisquare(*tab.T)
        ranks = np.mean([stats.rankdata(-row) for row in tab], axis=0)
        k, n = len(have), len(REPOS)
        fried[proto] = dict(chi2=float(res.statistic), p=float(res.pvalue), models=have,
                            mean_rank=dict(zip(have, map(float, ranks))), cd=float(q05[k] * np.sqrt(k * (k + 1) / (6 * n))))
    S["friedman"] = fried

    # ---- H2: within - LOPO drop per model, and difference of drops (transformer vs TF-IDF)
    drops, rows = {}, []
    for m in models:
        if m != "rule" and f"{m}|lopo" in main_res:
            d = diff_stats(main_res[f"{m}|within"], main_res[f"{m}|lopo"], bd(m, "within"), bd(m, "lopo"))
            drops[m] = d
    for (m, d), adj in zip(drops.items(), holm(np.array([d["p"] for d in drops.values()])) if drops else []):
        d["p_holm"] = float(adj)
        rows.append(dict(model=NAMES[m], drop=d["diff"], ci_low=d["ci"][0], ci_high=d["ci"][1], p=d["p"],
                         p_holm=d["p_holm"], cohen_d=d["cohen_d"], cliffs_delta=d["cliffs_delta"]))
    pd.DataFrame(rows).to_csv(OUT / "h2_generalisation_drop.csv", index=False)
    S["drops"] = drops
    S["pooled_gain"] = {m: diff_stats(main_res[f"{m}|pooled"], main_res[f"{m}|within"], bd(m, "pooled"), bd(m, "within"))
                        for m in models if m != "rule" and f"{m}|pooled" in main_res}
    did = {}
    for t in TRANSFORMERS:
        for c in TFIDF:
            if t in drops and c in drops:
                x = (bd(t, "within") - bd(t, "lopo")) - (bd(c, "within") - bd(c, "lopo"))
                did[f"{t}|{c}"] = dict(diff=drops[t]["diff"] - drops[c]["diff"], ci=ci(x), p=p_boot(x))
    S["drop_difference"] = did

    # ---- ablations (within-project)
    ab, rows = {}, []
    for m in models:
        if m == "rule":
            continue
        seeds = SEEDS[:3] if m in TRANSFORMERS else SEEDS
        lengths = {"roberta": [128, 256, 512], "setfit": [128, 256]}.get(m, [])
        cfgs = [("input", "title", dict(inp="title")), ("input", "body", dict(inp="body")), ("input", "both", {}),
                ("frac", "0.25", dict(frac=0.25)), ("frac", "0.5", dict(frac=0.5)), ("frac", "1.0", {})]
        cfgs += [("max_len", str(l), {} if l == 256 else dict(max_len=l)) for l in lengths]
        for factor, level, kw in cfgs:
            preds = [get(runs, m, "within", s, **kw) for s in seeds]
            preds = [p for p in preds if p is not None]
            if not preds:
                continue
            mat = np.array([per_repo_f1(p) for p in preds])
            dist = boot(preds, ("abl", m, factor, level))
            ab[f"{m}|{factor}|{level}"] = dict(mean=float(mat.mean()), std=float(mat.mean(1).std(ddof=1)) if len(preds) > 1 else 0.0,
                                               ci=ci(dist), n_seeds=len(preds))
            rows.append(dict(model=NAMES[m], factor=factor, level=level, macro_f1=mat.mean(),
                             std=ab[f"{m}|{factor}|{level}"]["std"], n_seeds=len(preds)))
    pd.DataFrame(rows).to_csv(OUT / "ablations.csv", index=False)
    S["ablations"] = ab
    # H3: title+body vs title only, and transformer advantage over TF-IDF per training size
    h3 = {"input": {}, "advantage": {}}
    ad = lambda m, f, l: _cache.get(("abl", m, f, l))
    for m in models:
        for other in ("title", "body"):
            a, b = ad(m, "input", "both"), ad(m, "input", other)
            if a is not None and b is not None:
                h3["input"][f"{m}|both-{other}"] = dict(diff=ab[f"{m}|input|both"]["mean"] - ab[f"{m}|input|{other}"]["mean"],
                                                      ci=ci(a - b), p=p_boot(a - b))
    for t in TRANSFORMERS:
        for c in TFIDF:
            dists = {f: (ad(t, "frac", f), ad(c, "frac", f)) for f in ("0.25", "0.5", "1.0")}
            dists = {f: (x, y) for f, (x, y) in dists.items() if x is not None and y is not None}
            if not {"0.25", "1.0"} <= set(dists):
                continue
            entry = {f: dict(diff=ab[f"{t}|frac|{f}"]["mean"] - ab[f"{c}|frac|{f}"]["mean"], ci=ci(x - y))
                     for f, (x, y) in dists.items()}
            x = (dists["0.25"][0] - dists["0.25"][1]) - (dists["1.0"][0] - dists["1.0"][1])
            entry["change_25_vs_100"] = dict(diff=entry["0.25"]["diff"] - entry["1.0"]["diff"], ci=ci(x), p=p_boot(x))
            h3["advantage"][f"{t}|{c}"] = entry
    S["h3"] = h3

    # ---- sensitivity: drop duplicated / conflicting / empty test issues
    train_text = set(TRAIN.text)
    conflicting = set(pd.concat([TRAIN, TEST]).groupby("text").label.nunique().loc[lambda s: s > 1].index)
    bad = np.where(TEST.text.isin(train_text) | TEST.text.isin(conflicting) | (TEST.body.str.strip() == ""))[0]
    sens, rows = {}, []
    for m in models:
        for proto in ("within", "lopo"):
            preds = seeds_of(runs, m, proto)
            if preds:
                v = float(np.mean([per_repo_f1(p, exclude=bad) for p in preds]))
                sens[f"{m}|{proto}"] = v
                rows.append(dict(model=NAMES[m], protocol=proto, all_issues=main_res[f"{m}|{proto}"]["mean"], cleaned=v,
                                 change=v - main_res[f"{m}|{proto}"]["mean"]))
    pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)
    S["sensitivity"] = dict(n_removed=int(len(bad)), values=sens)

    # ---- cost: training / inference time, size (within-project main runs)
    cost, rows = {}, []
    for m in models:
        sel = [r for r in runs.values() if r["model"] == m and r["input"] == "both" and r["frac"] == 1.0
               and r["max_len"] == (256 if m in TRANSFORMERS else 0)]
        entry = {}
        for proto in ("within", "lopo"):
            part = [r for r in sel if r["protocol"] == proto]
            if part:
                entry[proto] = dict(train_s=float(np.median([r["train_s"] for r in part])),
                                    ms_per_issue=float(1000 * np.median([r["infer_s"] / len(r["test_idx"]) for r in part])))
        part = [r for r in sel if r["protocol"] == "within"]
        entry["n_params"] = float(np.median([r.get("n_params", 0) for r in part])) if part else 0
        if m == "roberta":
            entry["epochs"] = float(np.mean([r["epochs"] for r in sel]))
        cost[m] = entry
        rows.append(dict(model=NAMES[m], n_params=entry["n_params"],
                         **{f"{p}_{k}": v for p in ("within", "lopo") if p in entry for k, v in entry[p].items()}))
    pd.DataFrame(rows).to_csv(OUT / "cost.csv", index=False)
    S["cost"] = cost

    # ---- hyperparameters chosen by cross-validation
    rows = [dict(model=NAMES[r["model"]], protocol=r["protocol"], repo=r["repo"], seed=r["seed"], **r["params"])
            for r in runs.values() if r.get("params") and r["input"] == "both" and r["frac"] == 1.0]
    pd.DataFrame(rows).sort_values(["model", "protocol", "repo", "seed"]).to_csv(OUT / "chosen_hyperparameters.csv", index=False)
    S["chosen"] = {m: {k: {str(a): int(b) for a, b in pd.Series([r["params"][k] for r in runs.values()
                   if r["model"] == m and r["protocol"] == "within" and r["input"] == "both" and r["frac"] == 1.0]).value_counts().items()}
                   for k in keys} for m, keys in (("lr", ["C"]), ("svm", ["C"]), ("fasttext", ["lr", "wordNgrams"])) if m in models}

    # ---- confusion matrices (summed over seeds, row-normalised)
    conf = {}
    for m in models:
        for proto in ("within", "lopo"):
            preds = seeds_of(runs, m, proto)
            if preds:
                c = sum(onehot(p, np.arange(len(TEST))).sum(0) for p in preds).reshape(3, 3)
                conf[f"{m}|{proto}"] = (c / c.sum(1, keepdims=True)).tolist()
    S["confusion"] = conf

    # ---- error analysis: test issues that every learned model gets wrong (within-project, majority vote)
    learned = [m for m in models if m != "rule"]
    maj = np.stack([majority(seeds_of(runs, m, "within")) for m in learned])
    wrong = (maj != y_all).all(0)
    S["errors"] = dict(all_models_wrong=int(wrong.sum()),
                       by_class={l: int(np.sum(wrong & (y_all == k))) for k, l in enumerate(LABELS)},
                       predicted_as={l: {p: int(np.sum(wrong & (y_all == i) & (maj[0] == j))) for j, p in enumerate(LABELS)}
                                     for i, l in enumerate(LABELS)})
    ex = TEST[wrong][["repo", "label"]].copy()   # no issue text: the dataset is not redistributed
    ex["predicted_by_" + learned[-1]] = [LABELS[k] for k in maj[-1][wrong]]
    ex.to_csv(OUT / "errors_all_models_wrong.csv", index_label="test_index")

    (ROOT / "results" / "summary.json").write_text(json.dumps(S, indent=1))
    print(f"analysed {len(runs)} runs ({len(missing)} missing)")
    for m in models:
        print(f"  {m:9s}", {p: round(100 * main_res[f'{m}|{p}']['mean'], 1) for p in ('within', 'pooled', 'lopo') if f'{m}|{p}' in main_res})


if __name__ == "__main__":
    main("--allow-partial" in sys.argv)
