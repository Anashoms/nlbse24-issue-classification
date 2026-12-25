"""Pilot baselines (no tuning, fixed hyperparameters): rule-based, TF-IDF+LR, TF-IDF+LinearSVC.

Protocols (all fit only on the official train split and are scored only on the official test split):
  within : one classifier per project (official NLBSE'24 rule), 300 train -> 300 test
  pooled : one classifier on all 5 projects (1500 train) -> each project's 300 test
  lopo   : leave-one-project-out; train on the other 4 projects (1200) -> held-out project's test
All preprocessing (TF-IDF) is fitted inside the pipeline on the training part only (no leakage).
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from baseline_rule import rule_predict
from data import LABELS, REPOS, ROOT, SEED, load_split

tr, te = load_split("train"), load_split("test")
rng = np.random.default_rng(SEED)


def tfidf():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           max_features=50000)


MODELS = {
    "Rule (keywords)": None,
    "TF-IDF + LR": lambda: make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000, random_state=SEED)),
    "TF-IDF + SVM": lambda: make_pipeline(tfidf(), LinearSVC(C=1.0, random_state=SEED)),
}


def fit_predict(name, train_df, test_df):
    if MODELS[name] is None:
        return rule_predict(test_df.text)
    m = MODELS[name]()
    m.fit(train_df.text, train_df.label)
    return m.predict(test_df.text)


def boot_ci(y, p, n=2000):
    idx = rng.integers(0, len(y), (n, len(y)))
    f = [f1_score(y[i], p[i], average="macro", labels=LABELS) for i in idx]
    return np.percentile(f, [2.5, 97.5])


rows, preds = [], []
for model in MODELS:
    for protocol in ("within", "pooled", "lopo"):
        for repo in REPOS:
            t = te[te.repo == repo]
            if protocol == "within":
                a = tr[tr.repo == repo]
            elif protocol == "pooled":
                a = tr
            else:
                a = tr[tr.repo != repo]
            p = fit_predict(model, a, t)
            y = t.label.to_numpy()
            lo, hi = boot_ci(y, p)
            rows.append(dict(model=model, protocol=protocol, repo=repo, n_train=len(a),
                             macro_f1=f1_score(y, p, average="macro", labels=LABELS),
                             acc=accuracy_score(y, p), ci_lo=lo, ci_hi=hi))
            preds.append(pd.DataFrame(dict(model=model, protocol=protocol, repo=repo,
                                           y=y, pred=p)))
res = pd.DataFrame(rows)
res.to_csv(ROOT / "results" / "baseline_per_repo.csv", index=False)
pd.concat(preds).to_csv(ROOT / "results" / "baseline_predictions.csv", index=False)
agg = res.groupby(["model", "protocol"]).agg(macro_f1=("macro_f1", "mean"), acc=("acc", "mean"),
                                           ci_lo=("ci_lo", "mean"), ci_hi=("ci_hi", "mean")).round(4)
agg.to_csv(ROOT / "results" / "baseline_summary.csv")
print(agg)
print(res.pivot_table(index=["model", "repo"], columns="protocol", values="macro_f1").round(3))
