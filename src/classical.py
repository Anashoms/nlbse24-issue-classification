"""Baseline and classical models: keyword rule, TF-IDF + LR, TF-IDF + linear SVM, fastText.

Hyperparameters are chosen by stratified 5-fold cross-validation *inside the training split* of each run.
    python classical.py          (all four models, parallel on the CPU)
"""
import os
import pickle
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import fasttext
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from baseline_rule import rule_predict
from common import done_keys, make_split, plan, run_key, save_run

warnings.filterwarnings("ignore")
fasttext.FastText.eprint = lambda *a, **k: None

GRIDS = {"lr": [0.1, 1, 10, 100], "svm": [0.01, 0.1, 1, 10]}
FT_GRID = [(lr, ng) for lr in (0.05, 0.1, 0.5) for ng in (1, 2)]


def tfidf():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)


def fit_linear(name, tr, seed):
    clf = LogisticRegression(max_iter=3000) if name == "lr" else LinearSVC()
    pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, {"clf__C": GRIDS[name]}, scoring="f1_macro", cv=cv).fit(tr.text, tr.label)
    n_params = int(gs.best_estimator_.named_steps["clf"].coef_.size)
    return (lambda texts: list(gs.predict(texts))), {"C": gs.best_params_["clf__C"]}, n_params, gs.best_estimator_


def ft_line(text):
    return " ".join(text.replace("__label__", "").split())      # organisers' template: collapse whitespace


def ft_train(texts, labels, lr, ngrams, seed):
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as fh:
        for t, l in zip(texts, labels):
            fh.write(f"__label__{l} {ft_line(t)}\n")
    try:
        return fasttext.train_supervised(input=fh.name, epoch=100, lr=lr, wordNgrams=ngrams, seed=seed,
                                         thread=1, bucket=200000, verbose=0)
    finally:
        os.unlink(fh.name)


def ft_predict(model, texts):
    # model.f.predict avoids the NumPy-2 incompatibility of FastText.predict
    out = []
    for t in texts:
        res = model.f.predict(ft_line(t) + "\n", 1, 0.0, "strict")
        out.append(res[0][1].replace("__label__", "") if res else "bug")
    return out


def fit_fasttext(tr, seed):
    texts, labels = tr.text.to_numpy(), tr.label.to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, labels))
    scores = {}
    for lr, ng in FT_GRID:
        s = []
        try:
            for a, b in folds:
                m = ft_train(texts[a], labels[a], lr, ng, seed)
                s.append(f1_score(labels[b], ft_predict(m, texts[b]), average="macro"))
        except RuntimeError:        # fastText diverged ("Encountered NaN") -> discard this setting
            continue
        scores[(lr, ng)] = np.mean(s)
    for lr, ng in sorted(scores, key=scores.get, reverse=True):
        try:
            model = ft_train(texts, labels, lr, ng, seed)
            break
        except RuntimeError:
            continue
    n_params = int((len(model.get_words()) + 200000) * model.get_dimension())
    return (lambda t: ft_predict(model, t)), {"lr": lr, "wordNgrams": ng}, n_params, None


def run(cfg):
    repo = None if cfg["repo"] == "all" else cfg["repo"]
    tr, te = make_split(cfg["protocol"], repo, cfg["input"], cfg["frac"], cfg["seed"])
    name, t0 = cfg["model"], time.time()
    if name == "rule":
        predict, params, n_params, obj = rule_predict, {}, 0, None
    elif name == "fasttext":
        predict, params, n_params, obj = fit_fasttext(tr, cfg["seed"])
    else:
        predict, params, n_params, obj = fit_linear(name, tr, cfg["seed"])
    train_s = time.time() - t0
    t1 = time.time()
    pred = list(predict(list(te.text)))
    info = dict(train_s=round(train_s, 3), infer_s=round(time.time() - t1, 3), n_params=n_params,
                params=params, n_train=len(tr))
    if obj is not None:
        info["size_mb"] = round(len(pickle.dumps(obj)) / 1e6, 3)
    return cfg, te.index.to_numpy(), pred, info


def main():
    todo = []
    for name in ("rule", "lr", "svm", "fasttext"):
        done = done_keys(name)
        todo += [c for c in plan(name, transformer=False) if run_key(c) not in done]
    print(f"classical: {len(todo)} runs", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as ex:
        for n, (cfg, idx, pred, info) in enumerate(ex.map(run, todo), 1):
            save_run(cfg, type("T", (), {"index": idx}), pred, **info)
            if n % 50 == 0 or n == len(todo):
                print(f"classical: {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
