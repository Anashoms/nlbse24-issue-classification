"""Exploratory data analysis: size, balance, length, duplicates, leakage checks, drift."""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from data import LABELS, REPOS, ROOT, load_split

tr, te = load_split("train"), load_split("test")
out = {}
out["n_train"], out["n_test"] = len(tr), len(te)
out["empty_body_train"] = int((tr.body.str.strip() == "").sum())
out["empty_body_test"] = int((te.body.str.strip() == "").sum())
out["created_range"] = [min(tr.created_at.min(), te.created_at.min()),
                        max(tr.created_at.max(), te.created_at.max())]

# length statistics
for d in (tr, te):
    d["title_words"] = d.title.str.split().str.len()
    d["body_words"] = d.body.str.split().str.len()
    d["has_code"] = d.body.str.contains("```")
    d["has_url"] = d.body.str.contains(r"https?://")
al = pd.concat([tr.assign(split="train"), te.assign(split="test")])
out["median_body_words"] = float(al.body_words.median())
out["median_title_words"] = float(al.title_words.median())
out["body_words_by_repo_median"] = al.groupby("repo").body_words.median().to_dict()
out["body_words_by_label_median"] = al.groupby("label").body_words.median().to_dict()
out["frac_body_over_200_words"] = float((al.body_words > 200).mean())
out["code_block_rate_by_label"] = al.groupby("label").has_code.mean().round(3).to_dict()
out["code_block_rate_by_repo"] = al.groupby("repo").has_code.mean().round(3).to_dict()

# duplicate / leakage checks
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
tr["k"], te["k"] = tr.text.map(norm), te.text.map(norm)
out["dup_within_train"] = int(tr.k.duplicated().sum())
out["dup_within_test"] = int(te.k.duplicated().sum())
out["exact_overlap_train_test"] = int(te.k.isin(set(tr.k)).sum())
out["title_overlap_train_test"] = int(te.title.str.lower().str.strip().isin(
    set(tr.title.str.lower().str.strip())).sum())
# conflicting labels for same text
g = al.assign(k=al.text.map(norm)).groupby("k").label.nunique()
out["texts_with_conflicting_labels"] = int((g > 1).sum())

# cross-project vocabulary drift (Jaccard of top-2000 word types)
cv = CountVectorizer(lowercase=True, max_features=None, token_pattern=r"(?u)\b[a-zA-Z_]{3,}\b")
vocab = {}
for r in REPOS:
    X = cv.fit_transform(tr[tr.repo == r].text)
    freq = np.asarray(X.sum(0)).ravel()
    names = np.array(cv.get_feature_names_out())
    vocab[r] = set(names[np.argsort(-freq)[:1000]])
J = pd.DataFrame([[len(vocab[a] & vocab[b]) / len(vocab[a] | vocab[b]) for b in REPOS] for a in REPOS],
                 index=REPOS, columns=REPOS).round(3)
out["vocab_jaccard_top1000"] = J.to_dict()
off = J.values[~np.eye(len(REPOS), dtype=bool)]
out["vocab_jaccard_offdiag_mean"] = float(off.mean())

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "eda_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
